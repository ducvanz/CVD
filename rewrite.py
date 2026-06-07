"""
Compression-Centric RAG Pipeline for LOCOMO Evaluation
=======================================================
Pipeline:
  Step 1 - Load LOCOMO data, call Grok API (round-robin) to create MemoChat memos per session.
           Save memos to memos_<sample_id>.json
  Step 2 - Embed memos with all-MiniLM-L6-v2, save embeddings. Then load QA pairs.
           Embed each question and retrieve top-3 matching sections.
  Step 3 - Print IDs of the top-3 matching sections.
  Step 4 - Dùng Groq rewrite ambiguous_query thành câu hỏi rõ nghĩa dựa trên context sessions.
"""

import os
import json
import time
import math
import argparse
import requests
import numpy as np
from pathlib import Path
from typing import Any
import re

from rank_bm25 import BM25Okapi


# ────────────────────────────────────────────────────────────────────────────
# BM25 helpers  (không thay đổi)
# ────────────────────────────────────────────────────────────────────────────

def tokenize_text(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    return text.split()


def retrieve_hybrid_multi(
    question: str,
    memo_records: list[dict],
    embeddings: np.ndarray,
    meta: list[dict],
    bm25_index: BM25Okapi,
    k_vector: int = 10,
    k_bm25: int = 10,
) -> list[dict]:

    embedder = get_embedder()
    q_vec = embedder.encode([question], normalize_embeddings=True)[0]
    vec_scores = embeddings @ q_vec

    best_by_section_vec = {}
    for idx, score in enumerate(vec_scores):
        rec_idx = meta[idx]["rec_idx"]
        if rec_idx not in best_by_section_vec or score > best_by_section_vec[rec_idx]["vector_score"]:
            rec = memo_records[rec_idx].copy()
            rec["vector_score"] = float(score)
            rec["score"] = float(score)
            rec["matched_text"] = meta[idx]["text"]
            best_by_section_vec[rec_idx] = rec

    top_vector = sorted(best_by_section_vec.values(), key=lambda x: x["vector_score"], reverse=True)[:k_vector]

    tokenized_query = tokenize_text(question)
    bm25_scores = bm25_index.get_scores(tokenized_query)

    best_by_section_bm25 = {}
    for idx, score in enumerate(bm25_scores):
        if score > 0:
            rec_idx = meta[idx]["rec_idx"]
            if rec_idx not in best_by_section_bm25 or score > best_by_section_bm25[rec_idx]["bm25_score"]:
                rec = memo_records[rec_idx].copy()
                rec["bm25_score"] = float(score)
                rec["score"] = float(score)
                rec["matched_text"] = meta[idx]["text"]
                best_by_section_bm25[rec_idx] = rec

    top_bm25 = sorted(best_by_section_bm25.values(), key=lambda x: x["bm25_score"], reverse=True)[:k_bm25]

    candidates_map = {}
    for rec in top_vector:
        candidates_map[rec["session_id"]] = rec
    for rec in top_bm25:
        if rec["session_id"] not in candidates_map:
            candidates_map[rec["session_id"]] = rec

    return list(candidates_map.values())


# ────────────────────────────────────────────────────────────────────────────
# Reranker  (không thay đổi)
# ────────────────────────────────────────────────────────────────────────────

_reranker = None

def get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        print("[INFO] Loading reranker ...")
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker


def memo_to_text(record: dict) -> str:
    memo = record.get("memo", {})
    parts = [
        f"Topic: {memo.get('topic', '')}",
        f"Summary: {memo.get('summary', '')}",
        f"Entities: {' '.join(memo.get('key_entities', []))}",
        f"Events: {' '.join(memo.get('key_events', []))}",
        f"Excerpt: {memo.get('dialogue_excerpt', '')}",
        f"Transcript: {record.get('transcript', '')}",
    ]
    return "\n".join(p for p in parts if p.strip())


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def rerank_sections(question: str, sections: list[dict]) -> list[dict]:
    reranker = get_reranker()
    pairs = [[question, memo_to_text(sec)] for sec in sections]
    scores = reranker.predict(pairs)
    reranked = []
    for sec, score in zip(sections, scores):
        sec = sec.copy()
        sec["rerank_score"] = sigmoid(float(score))
        reranked.append(sec)
    return sorted(reranked, key=lambda x: x["rerank_score"], reverse=True)


def adaptive_select_by_gap(
    reranked_sections: list[dict],
    max_k: int = 3,
    min_keep: int = 1,
    max_gap_from_top: float = 0.15,
) -> list[dict]:
    if not reranked_sections:
        return []
    selected = reranked_sections[:min_keep]
    top_score = reranked_sections[0]["rerank_score"]
    for sec in reranked_sections[min_keep:max_k]:
        gap = top_score - sec["rerank_score"]
        if gap <= max_gap_from_top:
            selected.append(sec)
        else:
            break
    return selected


# ────────────────────────────────────────────────────────────────────────────
# 0. Load API keys  (không thay đổi)
# ────────────────────────────────────────────────────────────────────────────

def load_api_keys(env_path: str = ".env") -> list[str]:
    keys_raw = os.getenv("GROQ_API_KEYS")
    if keys_raw:
        keys = [k.strip() for k in re.split(r"[;,\s]+", keys_raw) if k.strip()]
        if keys:
            return keys

    single_key = os.getenv("GROQ_API_KEY")
    if single_key:
        return [single_key.strip()]

    env_file = Path(env_path)
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            name = name.strip()
            value = value.strip().strip('"').strip("'")
            if name == "GROQ_API_KEYS":
                keys = [k.strip() for k in re.split(r"[;,\s]+", value) if k.strip()]
                if keys:
                    return keys
            if name == "GROQ_API_KEY" and value:
                return [value]

    raise ValueError(
        "No Groq API keys found. Add GROQ_API_KEY=... or "
        "GROQ_API_KEYS=key1,key2,... to your .env file."
    )


def _strip_json_fence(raw: str) -> str:
    raw = raw.strip()
    if not raw.startswith("```"):
        return raw
    raw = raw.split("```", 2)[1].strip()
    if raw.lower().startswith("json"):
        raw = raw[4:].strip()
    return raw


class RoundRobinKeyManager:
    def __init__(self, keys: list[str]):
        self.keys = keys
        self._index = 0

    def next(self) -> str:
        key = self.keys[self._index % len(self.keys)]
        self._index += 1
        return key


# ────────────────────────────────────────────────────────────────────────────
# 1. Grok API — tạo memo  (không thay đổi)
# ────────────────────────────────────────────────────────────────────────────

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


def build_session_text(session_turns: list[dict]) -> str:
    lines = []
    for turn in session_turns:
        speaker = turn.get("speaker", "Unknown")
        text    = turn.get("text", "")
        dia_id  = turn.get("dia_id", "")
        lines.append(f"[{dia_id}] {speaker}: {text}")
    return "\n".join(lines)


MEMO_SYSTEM_PROMPT = """You are an expert conversation analyst. 
Given a conversation transcript, extract a structured memo in JSON format.
Return ONLY valid JSON, no markdown, no preamble.

JSON schema:
{
  "topic": "<main topic keywords, comma-separated>",
  "summary": "<concise summary of the conversation>",
  "key_entities": ["<entity1>", "<entity2>", ...],
  "key_events": ["<event1>", "<event2>", ...],
  "dialogue_excerpt": "<1-3 most representative exchanges>"
}"""


def call_grok_memo(
    session_text: str,
    key_manager: RoundRobinKeyManager,
    max_retries: int = 10,
) -> dict:
    try:
        from groq import Groq
    except ImportError as e:
        raise ImportError("groq package is not installed. Run: pip install groq") from e

    prompt = f"Create a structured memo for this conversation:\n\n{session_text}"

    for attempt in range(max_retries):
        api_key = key_manager.next()
        client = Groq(api_key=api_key)
        try:
            response = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": MEMO_SYSTEM_PROMPT},
                    {"role": "user",   "content": prompt},
                ],
                temperature=0.2,
                max_tokens=512,
            )
            raw = response.choices[0].message.content
            if not raw:
                raise ValueError("Groq returned empty content.")
            return json.loads(_strip_json_fence(raw))
        except Exception as e:
            print(f"  [WARN] Groq attempt {attempt + 1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(10)

    print("  [ERROR] All retries exhausted. Returning empty memo.")
    return {
        "topic": "",
        "summary": "Memo generation failed.",
        "key_entities": [],
        "key_events": [],
        "dialogue_excerpt": "",
    }


# ────────────────────────────────────────────────────────────────────────────
# 1 (main). Process one LOCOMO sample → list of memos  (không thay đổi)
# ────────────────────────────────────────────────────────────────────────────

def extract_sessions(sample: dict) -> list[dict]:
    sessions = []
    i = 1
    while True:
        key      = f"session_{i}"
        date_key = f"session_{i}_date_time"
        if key not in sample.get("conversation", {}):
            break
        turns     = sample["conversation"][key]
        date_time = sample["conversation"].get(date_key, "")
        sessions.append({"session_id": key, "date_time": date_time, "turns": turns})
        i += 1
    return sessions


def process_sample(
    sample: dict,
    key_manager: RoundRobinKeyManager,
    output_dir: Path,
    delay: float = 0.5,
) -> list[dict]:
    sample_id = sample.get("sample_id", "unknown")
    out_file  = output_dir / f"memos_{sample_id}.json"

    if out_file.exists():
        print(f"  [SKIP] {out_file.name} already exists.")
        return json.loads(out_file.read_text())

    sessions     = extract_sessions(sample)
    memo_records = []

    for sess in sessions:
        print(f"  Processing {sample_id} / {sess['session_id']} ...")
        session_text = build_session_text(sess["turns"])
        memo_data    = call_grok_memo(session_text, key_manager)
        record = {
            "sample_id":  sample_id,
            "session_id": sess["session_id"],
            "date_time":  sess["date_time"],
            "turn_ids":   [t.get("dia_id", "") for t in sess["turns"] if t.get("dia_id")],
            "memo":       memo_data,
            "transcript": session_text,
        }
        memo_records.append(record)
        time.sleep(delay)

    out_file.write_text(
        json.dumps(memo_records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"  [SAVED] {out_file.name} ({len(memo_records)} memos)")
    return memo_records


# ────────────────────────────────────────────────────────────────────────────
# 2. Embedding  (không thay đổi)
# ────────────────────────────────────────────────────────────────────────────

_embedder = None

def get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        print("[INFO] Loading multi-qa-mpnet-base-dot-v1 ...")
        _embedder = SentenceTransformer("multi-qa-mpnet-base-dot-v1")
    return _embedder


def transcript_to_chunks(transcript: str, window_size: int = 6, step: int = 3):
    turns  = transcript.split("\n")
    chunks = []
    for i in range(0, len(turns), step):
        chunk = "\n".join(turns[i : i + window_size]).strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def memo_to_texts(record: dict) -> list[str]:
    memo = record.get("memo", {})
    base_context = f"Topic: {memo.get('topic', '')} | Summary: {memo.get('summary', '')}"
    full_memo_text = "\n".join([
        base_context,
        f"Entities: {' '.join(memo.get('key_entities', []))}",
        f"Events: {' '.join(memo.get('key_events', []))}",
    ])
    texts = [full_memo_text]
    for chunk in transcript_to_chunks(record["transcript"]):
        texts.append(f"{base_context}\nDialogue:\n{chunk}")
    return texts


def embed_and_save_multi(
    memo_records: list[dict],
    sample_id: str,
    output_dir: Path,
):
    emb_file  = output_dir / f"embeddings_multi_{sample_id}.npy"
    meta_file = output_dir / f"embeddings_multi_{sample_id}_meta.json"
    embedder  = get_embedder()

    all_texts, meta = [], []
    for rec_idx, rec in enumerate(memo_records):
        for idx, text in enumerate(memo_to_texts(rec)):
            all_texts.append(text)
            meta.append({
                "rec_idx":    rec_idx,
                "sample_id":  rec.get("sample_id"),
                "session_id": rec.get("session_id"),
                "date_time":  rec.get("date_time"),
                "turn_ids":   rec.get("turn_ids", []),
                "text":       text,
                "chunk_idx":  idx,
            })

    embeddings = embedder.encode(all_texts, normalize_embeddings=True, show_progress_bar=True)
    np.save(str(emb_file), embeddings)
    meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return embeddings, meta


# ────────────────────────────────────────────────────────────────────────────
# 3. Retrieval helpers  (không thay đổi)
# ────────────────────────────────────────────────────────────────────────────

def evidence_to_sections(evidence: list[str]) -> set[int]:
    sections = set()
    for ev in evidence:
        match = re.search(r"D\s*(\d+)", str(ev), flags=re.IGNORECASE)
        if match:
            sections.add(int(match.group(1)))
    return sections


def retrieved_to_sections(top_sections: list[dict]) -> set[int]:
    sections = set()
    for sec in top_sections:
        session_id = str(sec.get("session_id", ""))
        match = re.search(r"session[_\-\s]*(\d+)", session_id, flags=re.IGNORECASE)
        if match:
            sections.add(int(match.group(1)))
            continue
        for turn_id in sec.get("turn_ids", []):
            turn_match = re.search(r"D\s*(\d+)", str(turn_id), flags=re.IGNORECASE)
            if turn_match:
                sections.add(int(turn_match.group(1)))
                break
    return sections


def evaluate_top_k_sections(evidence: list[str], top_sections: list[dict]) -> dict:
    gold_sections      = evidence_to_sections(evidence)
    retrieved_sections = retrieved_to_sections(top_sections)
    matched_sections   = gold_sections & retrieved_sections
    return {
        "gold_sections":       sorted(gold_sections),
        "retrieved_sections":  sorted(retrieved_sections),
        "matched_sections":    sorted(matched_sections),
        "hit_at_k":            len(matched_sections) > 0,
        "section_recall_at_k": (
            len(matched_sections) / len(gold_sections) if gold_sections else None
        ),
    }


# ────────────────────────────────────────────────────────────────────────────
# 4. MỚI — Groq query rewriter
#    Nhận ambiguous_query + context từ các session retrieved
#    Trả về câu hỏi đã được làm rõ đại từ
# ────────────────────────────────────────────────────────────────────────────

REWRITE_SYSTEM_PROMPT = """You are a query clarification expert.

You will receive:
1. An AMBIGUOUS QUESTION that contains pronouns or vague references (e.g. "she", "he", "they", "it", "there").
2. RAW CONVERSATION TRANSCRIPTS from the relevant sessions, including speaker names and dialogue turns.

Your task:
- Read the transcripts carefully to identify what each pronoun or vague reference refers to.
- Rewrite the ambiguous question into a clear, self-contained question by replacing all pronouns and vague references with the actual names, entities, or specifics found in the transcripts.
- Do NOT change the intent or meaning of the question.
- Do NOT add information that is not in the transcripts.
- Return ONLY the rewritten question as plain text, nothing else."""


# Giới hạn số ký tự tối đa mỗi transcript để tránh tràn context window Groq
_TRANSCRIPT_CHAR_LIMIT = 3000


def _truncate_transcript(transcript: str, char_limit: int = _TRANSCRIPT_CHAR_LIMIT) -> str:
    """
    Giữ lại phần đầu và phần cuối của transcript nếu quá dài.
    Phần đầu thường giới thiệu nhân vật, phần cuối thường chứa sự kiện gần nhất.
    """
    if len(transcript) <= char_limit:
        return transcript
    half = char_limit // 2
    head = transcript[:half]
    tail = transcript[-half:]
    return head + "\n[... truncated ...]\n" + tail


def call_groq_rewrite(
    ambiguous_query: str,
    context_sessions: list[dict],
    key_manager: RoundRobinKeyManager,
    max_retries: int = 5,
) -> str:
    """
    Dùng Groq để rewrite ambiguous_query thành câu hỏi rõ nghĩa.

    Hướng 1: Gửi transcript thô của từng session retrieved thay vì memo tóm tắt,
    giúp LLM có đủ chi tiết (tên người, thời gian, sự kiện cụ thể) để resolve pronoun.

    context_sessions: danh sách memo record đã retrieved (top sections).
    Trả về chuỗi câu hỏi đã rewrite, hoặc ambiguous_query gốc nếu thất bại.
    """
    try:
        from groq import Groq
    except ImportError as e:
        raise ImportError("groq package is not installed. Run: pip install groq") from e

    # Xây dựng context từ TRANSCRIPT THÔ của từng session
    context_parts = []
    for i, sec in enumerate(context_sessions, 1):
        session_id = sec.get("session_id", f"session_{i}")
        date_time  = sec.get("date_time", "")
        transcript = sec.get("transcript", "").strip()

        header = (
            f"--- Session {i} ({session_id}"
            + (f", {date_time}" if date_time else "")
            + " ) ---"
        )

        if transcript:
            body = _truncate_transcript(transcript)
        else:
            # Fallback: nếu không có transcript, dùng memo excerpt
            memo = sec.get("memo", {})
            body = "\n".join(filter(None, [
                memo.get("dialogue_excerpt", ""),
                f"Summary: {memo.get('summary', '')}",
            ]))

        context_parts.append(f"{header}\n{body}")

    context_text = "\n\n".join(context_parts) if context_parts else "(no context retrieved)"

    user_prompt = (
        f"AMBIGUOUS QUESTION:\n{ambiguous_query}\n\n"
        f"RAW CONVERSATION TRANSCRIPTS:\n{context_text}\n\n"
        f"Rewritten question:"
    )

    for attempt in range(max_retries):
        api_key = key_manager.next()
        client  = Groq(api_key=api_key)
        try:
            response = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
                    {"role": "user",   "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=256,
            )
            raw = response.choices[0].message.content
            if raw:
                return raw.strip()
            raise ValueError("Groq returned empty content.")
        except Exception as e:
            print(f"  [WARN] Groq rewrite attempt {attempt + 1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(5)

    print("  [ERROR] Rewrite failed, returning original ambiguous query.")
    return ambiguous_query


# ────────────────────────────────────────────────────────────────────────────
# MỚI — Load file QA riêng biệt
# Cấu trúc: { "<sample_id>": { "<dia_id>": [ {qa_index, category, evidence,
#            original_question, ambiguous_query}, ... ], ... }, ... }
# ────────────────────────────────────────────────────────────────────────────

def load_qa_file(qa_path: str) -> dict:
    """
    Load file QA riêng và trả về dict:
        { sample_id -> [ {qa_index, category, evidence,
                          original_question, ambiguous_query,
                          source_dia_id}, ... ] }

    File có thể có hai dạng:
      A) { "0": { "D1": [...], "D2": [...] }, "1": {...} }   ← sample key là int string
      B) { "sample_abc": { "D1": [...] }, ... }               ← sample key là sample_id thực
    """
    with open(qa_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    result = {}
    for sample_key, dia_dict in raw.items():
        qa_list = []
        for dia_id, items in dia_dict.items():
            for item in items:
                entry = {
                    "qa_index":          item.get("qa_index"),
                    "category":          item.get("category", -1),
                    "evidence":          item.get("evidence", []),
                    "original_question": item.get("original_question", ""),
                    "ambiguous_query":   item.get("ambiguous_query", ""),
                    "source_dia_id":     dia_id,   # D1, D2, ... — giữ lại để debug
                }
                qa_list.append(entry)
        result[sample_key] = qa_list

    return result


# ────────────────────────────────────────────────────────────────────────────
# Main orchestrator  (cập nhật để dùng QA file riêng + step 4 rewrite)
# ────────────────────────────────────────────────────────────────────────────

def run_pipeline(
    locomo_path: str,
    qa_path: str,
    output_dir: str = "output",
    top_k: int = 3,
    max_samples: int | None = None,
    env_path: str = ".env",
    api_delay: float = 0.5,
    qa_keys: list[str] | None = None,
):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load API keys ────────────────────────────────────────────────────
    keys        = load_api_keys(env_path)
    key_manager = RoundRobinKeyManager(keys)
    print(f"[INFO] Loaded {len(keys)} Groq API key(s) (round-robin).")

    # ── Load LOCOMO data ─────────────────────────────────────────────────
    print(f"[INFO] Loading LOCOMO from: {locomo_path}")
    with open(locomo_path, "r", encoding="utf-8") as f:
        locomo_data = json.load(f)

    if isinstance(locomo_data, dict):
        samples = [locomo_data]
    elif isinstance(locomo_data, list):
        samples = locomo_data
    else:
        raise ValueError("Unexpected LOCOMO format.")

    if max_samples is not None:
        samples = samples[:max_samples]

    # ── Load QA file riêng ───────────────────────────────────────────────
    print(f"[INFO] Loading QA pairs from: {qa_path}")
    qa_data = load_qa_file(qa_path)

    # Tạo index sample_id → sample để tra nhanh
    sample_index = {str(s.get("sample_id", i)): s for i, s in enumerate(samples)}
    # Fallback: nếu key QA là "0", "1", "2"... map theo thứ tự
    ordered_sample_ids = [str(s.get("sample_id", i)) for i, s in enumerate(samples)]

    # ── Lọc QA keys nếu được chỉ định ──────────────────────────────────────
    if qa_keys is not None:
        unknown = [k for k in qa_keys if k not in qa_data]
        if unknown:
            print(f"[WARN] Các QA key không tồn tại trong file: {unknown}")
        qa_data = {k: v for k, v in qa_data.items() if k in qa_keys}
        print(f"[INFO] Chỉ chạy QA key(s): {list(qa_data.keys())}")

    print(f"[INFO] Processing {len(samples)} sample(s).\n")

    all_results = []

    for qa_key, qa_list in qa_data.items():
        # Tìm sample tương ứng: ưu tiên khớp sample_id thực,
        # fallback về index số thứ tự
        if qa_key in sample_index:
            sample = sample_index[qa_key]
        elif qa_key.isdigit() and int(qa_key) < len(samples):
            sample = samples[int(qa_key)]
        else:
            print(f"[WARN] Không tìm được sample cho QA key '{qa_key}', bỏ qua.")
            continue

        sample_id = sample.get("sample_id", qa_key)
        print(f"━━━ Sample: {sample_id}  (QA key: {qa_key}) ━━━")

        # ── STEP 1: Load memos ───────────────────────────────────────────
        memo_file = out_dir / f"memos_{sample_id}.json"
        if not memo_file.exists():
            raise FileNotFoundError(
                f"Không thấy memo đã lưu: {memo_file}. "
                "Hãy chạy bước tạo memo trước."
            )
        print(f"[STEP 1] Loading saved memos from {memo_file.name} ...")
        memo_records = json.loads(memo_file.read_text(encoding="utf-8"))

        # ── STEP 2: Load embeddings ──────────────────────────────────────
        print("[STEP 2] Loading embeddings ...")
        emb_file  = out_dir / f"embeddings_multi_{sample_id}.npy"
        meta_file = out_dir / f"embeddings_multi_{sample_id}_meta.json"
        embeddings     = np.load(emb_file)
        embedding_meta = json.loads(meta_file.read_text(encoding="utf-8"))

        # BM25 index
        print(f"[INFO] Building BM25 index for sample {sample_id}...")
        corpus_tokens = [tokenize_text(m["text"]) for m in embedding_meta]
        bm25_index    = BM25Okapi(corpus_tokens)

        print(f"[INFO] {len(qa_list)} QA pair(s) for this sample.\n")

        for i, qa in enumerate(qa_list):
            ambiguous_query   = qa.get("ambiguous_query", "")
            original_question = qa.get("original_question", "")
            evidence          = qa.get("evidence", [])
            category          = qa.get("category", -1)
            qa_index          = qa.get("qa_index", i)
            source_dia_id     = qa.get("source_dia_id", "")

            print(f"  Q{i+1} [cat={category}, dia={source_dia_id}, idx={qa_index}]")
            print(f"  Ambiguous query   : {ambiguous_query}")
            print(f"  Original question : {original_question}")
            print(f"  Expected evidence : {evidence}")

            # ── STEP 3: Retrieve bằng ambiguous_query ───────────────────
            candidate_sections = retrieve_hybrid_multi(
                question=ambiguous_query,
                memo_records=memo_records,
                embeddings=embeddings,
                meta=embedding_meta,
                bm25_index=bm25_index,
                k_vector=10,
                k_bm25=10,
            )
            reranked_sections = rerank_sections(ambiguous_query, candidate_sections)
            top_sections = adaptive_select_by_gap(
                reranked_sections,
                max_k=5,
                min_keep=1,
                max_gap_from_top=1.5,
            )

            eval_result = evaluate_top_k_sections(evidence, top_sections)

            print("  [EVAL]")
            print(f"    Gold sections     : {eval_result['gold_sections']}")
            print(f"    Retrieved sections: {eval_result['retrieved_sections']}")
            print(f"    Matched sections  : {eval_result['matched_sections']}")
            print(f"    Hit@{top_k}        : {eval_result['hit_at_k']}")
            print(f"    Recall@{top_k}     : {eval_result['section_recall_at_k']}")

            # ── STEP 4: Groq rewrite query ───────────────────────────────
            print("  [STEP 4] Rewriting ambiguous query via Groq ...")
            rewritten_query = call_groq_rewrite(
                ambiguous_query=ambiguous_query,
                context_sessions=top_sections,
                key_manager=key_manager,
            )
            time.sleep(api_delay)

            print(f"  Rewritten query   : {rewritten_query}\n")

            all_results.append({
                "sample_id":        sample_id,
                "qa_key":           qa_key,
                "qa_index":         qa_index,
                "source_dia_id":    source_dia_id,
                "category":         category,
                "evidence":         evidence,
                # ── 3 câu hỏi ──
                "ambiguous_query":   ambiguous_query,
                "rewritten_query":   rewritten_query,
                "original_question": original_question,
                # ── retrieval info ──
                "eval":             eval_result,
                "retrieved": [
                    {
                        "session_id": s["session_id"],
                        "date_time":  s["date_time"],
                        "score":      s["score"],
                    }
                    for s in top_sections
                ],
            })

    # ── Save results ──────────────────────────────────────────────────────
    results_file = out_dir / "retrieval_results.json"
    results_file.write_text(json.dumps(all_results, ensure_ascii=False, indent=2))
    print(f"\n[DONE] Results saved to {results_file}")


# ────────────────────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compression-Centric RAG pipeline for LOCOMO evaluation."
    )
    parser.add_argument(
        "locomo_path",
        help="Path to the LOCOMO dataset JSON file.",
    )
    parser.add_argument(
        "--qa_path",
        required=True,
        help="Path to the separate QA JSON file (ambiguous_query format).",
    )
    parser.add_argument(
        "--output_dir",
        default="output",
        help="Directory to save memos, embeddings, and results. (default: output)",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=3,
        help="Number of top sections to retrieve per question. (default: 3)",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Limit the number of LOCOMO samples to process.",
    )
    parser.add_argument(
        "--env",
        default=".env",
        help="Path to .env file containing GROQ_API_KEYS. (default: .env)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Seconds to wait between Groq API calls. (default: 0.5)",
    )
    parser.add_argument(
        "--qa_keys",
        nargs="+",
        default=None,
        metavar="KEY",
        help='Chỉ chạy các QA key cụ thể trong file QA (e.g. --qa_keys 0 2 5). '
             'Mặc định chạy tất cả.',
    )

    args = parser.parse_args()
    run_pipeline(
        locomo_path=args.locomo_path,
        qa_path=args.qa_path,
        output_dir=args.output_dir,
        top_k=args.top_k,
        max_samples=args.max_samples,
        env_path=args.env,
        api_delay=args.delay,
        qa_keys=args.qa_keys,
    )