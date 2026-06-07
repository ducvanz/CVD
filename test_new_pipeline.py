"""
Compression-Centric RAG Pipeline for LOCOMO Evaluation
=======================================================
Pipeline:
  Step 1 - Load LOCOMO data, call Grok API (round-robin) to create MemoChat memos per session.
           Save memos to memos_<sample_id>.json
  Step 2 - Embed memos with all-MiniLM-L6-v2, save embeddings. Then load QA pairs.
           Embed each question and retrieve top-3 matching sections.
  Step 3 - Print IDs of the top-3 matching sections.
  Step 4 - (Skeleton) Iterate over retrieved sections to find matching dialogue turns.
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
import os
import re
import json
import time
import math
import argparse
import requests
import numpy as np
from rank_bm25 import BM25Okapi
#------------------bm25-------


def tokenize_text(text: str) -> list[str]:
    """
    Hàm chuẩn hóa văn bản cho BM25:
    Chuyển thành chữ thường, xóa dấu câu và tách từ.
    """
    text = text.lower()
    # Giữ lại chữ cái, số và khoảng trắng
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
    
    # ==========================================
    # 1. VECTOR SEARCH (TÌM THEO NGỮ NGHĨA)
    # ==========================================
    embedder = get_embedder()
    q_vec = embedder.encode([question], normalize_embeddings=True)[0]
    vec_scores = embeddings @ q_vec

    best_by_section_vec = {}
    for idx, score in enumerate(vec_scores):
        rec_idx = meta[idx]["rec_idx"]
        # SỬA LỖI Ở ĐÂY: Đổi "score" thành "vector_score"
        if rec_idx not in best_by_section_vec or score > best_by_section_vec[rec_idx]["vector_score"]:
            rec = memo_records[rec_idx].copy()
            rec["vector_score"] = float(score)
            # Khởi tạo luôn score mặc định để tránh lỗi ở các hàm khác nếu có gọi đến "score"
            rec["score"] = float(score) 
            rec["matched_text"] = meta[idx]["text"] 
            best_by_section_vec[rec_idx] = rec

    top_vector = sorted(best_by_section_vec.values(), key=lambda x: x["vector_score"], reverse=True)[:k_vector]

    # ==========================================
    # 2. BM25 SEARCH (TÌM THEO TỪ KHÓA CHÍNH XÁC)
    # ==========================================
    tokenized_query = tokenize_text(question)
    bm25_scores = bm25_index.get_scores(tokenized_query)

    best_by_section_bm25 = {}
    for idx, score in enumerate(bm25_scores):
        if score > 0:
            rec_idx = meta[idx]["rec_idx"]
            # SỬA LỖI Ở ĐÂY: Đổi "score" thành "bm25_score"
            if rec_idx not in best_by_section_bm25 or score > best_by_section_bm25[rec_idx]["bm25_score"]:
                rec = memo_records[rec_idx].copy()
                rec["bm25_score"] = float(score)
                # Gán score = điểm BM25 (đã chuẩn hóa sương sương) để tránh lỗi format
                rec["score"] = float(score)
                rec["matched_text"] = meta[idx]["text"] 
                best_by_section_bm25[rec_idx] = rec

    top_bm25 = sorted(best_by_section_bm25.values(), key=lambda x: x["bm25_score"], reverse=True)[:k_bm25]

    # ==========================================
    # 3. GỘP (MERGE) VÀ LOẠI TRÙNG LẶP
    # ==========================================
    candidates_map = {}
    
    for rec in top_vector:
        candidates_map[rec["session_id"]] = rec
        
    for rec in top_bm25:
        if rec["session_id"] not in candidates_map:
            candidates_map[rec["session_id"]] = rec

    return list(candidates_map.values())


#--------------------------------------------------
# Rernk
#------------------------

_reranker = None

def get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        print("[INFO] Loading reranker ...")
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker

# def get_reranker():
#     global _reranker
#     if _reranker is None:
#         from sentence_transformers import CrossEncoder
#         print("[INFO] Loading reranker ...")
#         _reranker = CrossEncoder(r"D:\models\ms-marco-L12")
#     return _reranker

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

import math

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def rerank_sections(question: str, sections: list[dict]) -> list[dict]:
    reranker = get_reranker()

    pairs = [
        [question, memo_to_text(sec)]
        for sec in sections
    ]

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


#---------------------------------
# Nhap
#--------------------------------




# ────────────────────────────────────────────────────────────────────────────
# 0. Load Grok API keys from .env (round-robin)
# ────────────────────────────────────────────────────────────────────────────

def load_api_keys(env_path: str = ".env") -> list[str]:
    """Read Groq API keys from environment or .env file."""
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
    """Cycles through a list of API keys in round-robin order."""

    def __init__(self, keys: list[str]):
        self.keys = keys
        self._index = 0

    def next(self) -> str:
        key = self.keys[self._index % len(self.keys)]
        self._index += 1
        return key


# ────────────────────────────────────────────────────────────────────────────
# 1. Grok API call to create a MemoChat memo for one session
# ────────────────────────────────────────────────────────────────────────────

from groq import Groq
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


def build_session_text(session_turns: list[dict]) -> str:
    """Convert a list of dialogue turns into a readable transcript."""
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
    key_manager,
    max_retries: int = 10,
) -> dict:
    """Call Groq API to summarize a session into a MemoChat memo."""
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
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=512,
            )

            raw = response.choices[0].message.content
            if not raw:
                raise ValueError("Groq returned empty content.")

            memo = json.loads(_strip_json_fence(raw))
            return memo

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
# 1 (main). Process one LOCOMO sample → list of memos with metadata
# ────────────────────────────────────────────────────────────────────────────

def extract_sessions(sample: dict) -> list[dict]:
    """
    Pull all session_N / session_N_date_time pairs from a LOCOMO sample.
    Returns a list of dicts: {session_id, date_time, turns}
    """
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
    """
    Step 1: For each session in a sample, call Grok to create a memo.
    Saves memos_<sample_id>.json in output_dir.
    Returns the list of memo records.
    """
    sample_id = sample.get("sample_id", "unknown")
    out_file  = output_dir / f"memos_{sample_id}.json"

    # Skip if already done
    if out_file.exists():
        print(f"  [SKIP] {out_file.name} already exists.")
        return json.loads(out_file.read_text())

    sessions   = extract_sessions(sample)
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
            # Full transcript kept for retrieval fallback
            "transcript": session_text,
        }
        memo_records.append(record)
        time.sleep(delay)

    out_file.write_text(
        json.dumps(memo_records, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print(f"  [SAVED] {out_file.name} ({len(memo_records)} memos)")
    return memo_records


# ────────────────────────────────────────────────────────────────────────────
# 2. Embedding with all-MiniLM-L6-v2
# ────────────────────────────────────────────────────────────────────────────

_embedder = None  # lazy-loaded

def get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        print("[INFO] Loading all-MiniLM-L6-v2 ...")
        # _embedder = SentenceTransformer("BAAI/bge-base-en-v1.5"")
        _embedder = SentenceTransformer("multi-qa-mpnet-base-dot-v1")
    return _embedder

def transcript_to_chunks(transcript: str, window_size: int = 6, step: int = 3):
    """
    Sử dụng sliding window: Mỗi chunk có 6 turns, trượt đi 3 turns.
    Như vậy chunk 1 (0-5), chunk 2 (3-8), chunk 3 (6-11)... đảm bảo tính liên tục.
    """
    turns = transcript.split("\n")
    chunks = []
    
    for i in range(0, len(turns), step):
        chunk = "\n".join(turns[i : i + window_size]).strip()
        if chunk:
            chunks.append(chunk)
            
    return chunks

# def memo_to_texts(record: dict) -> list[str]:
#     memo = record.get("memo", {})

#     texts = [
#         f"Topic: {memo.get('topic', '')}",
#         f"Summary: {memo.get('summary', '')}",
#         f"Entities: {' '.join(memo.get('key_entities', []))}",
#         f"Events: {' '.join(memo.get('key_events', []))}",
#         f"Excerpt: {memo.get('dialogue_excerpt', '')}",
#         # f"Transcript: {record.get('transcript', '')}",
#     ]
#     texts.extend(
#         transcript_to_chunks(record["transcript"])
#     )
#     return texts

#     # return [t for t in texts if t.strip()]

def memo_to_texts(record: dict) -> list[str]:
    memo = record.get("memo", {})
    
    # 1. Tạo một "ngữ cảnh nền" (Base context)
    base_context = f"Topic: {memo.get('topic', '')} | Summary: {memo.get('summary', '')}"
    
    # 2. Vector tổng quát đại diện cho toàn bộ session
    full_memo_text = "\n".join([
        base_context,
        f"Entities: {' '.join(memo.get('key_entities', []))}",
        f"Events: {' '.join(memo.get('key_events', []))}"
    ])
    texts = [full_memo_text]

    # 3. NHÚNG ngữ cảnh nền vào TỪNG CHUNK hội thoại
    raw_chunks = transcript_to_chunks(record["transcript"])
    for chunk in raw_chunks:
        enriched_chunk = f"{base_context}\nDialogue:\n{chunk}"
        texts.append(enriched_chunk)

    return texts



def embed_and_save_multi(
    memo_records: list[dict],
    sample_id: str,
    output_dir: Path,
):
    emb_file = output_dir / f"embeddings_multi_{sample_id}.npy"
    meta_file = output_dir / f"embeddings_multi_{sample_id}_meta.json"

    embedder = get_embedder()

    all_texts = []
    meta = []

    for rec_idx, rec in enumerate(memo_records):

        section_texts = memo_to_texts(rec)

        for idx, text in enumerate(section_texts):

            all_texts.append(text)

            meta.append({
                "rec_idx": rec_idx,
                "sample_id": rec.get("sample_id"),
                "session_id": rec.get("session_id"),
                "date_time": rec.get("date_time"),
                "turn_ids": rec.get("turn_ids", []),
                "text": text,
                "chunk_idx": idx,
            })

    embeddings = embedder.encode(
        all_texts,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    np.save(str(emb_file), embeddings)

    meta_file.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return embeddings, meta


# ────────────────────────────────────────────────────────────────────────────
# 3. Retrieval: top-K sections for a question
# ────────────────────────────────────────────────────────────────────────────

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity between query vector a and matrix b."""
    # Both are already L2-normalized → dot product = cosine similarity
    return b @ a


def retrieve_top_k_multi(
    question: str,
    memo_records: list[dict],
    embeddings: np.ndarray,
    meta: list[dict],
    k: int = 10,
) -> list[dict]:
    embedder = get_embedder()
    q_vec = embedder.encode([question], normalize_embeddings=True)[0]

    scores = embeddings @ q_vec

    best_by_section = {}

    for idx, score in enumerate(scores):
        m = meta[idx]
        rec_idx = m["rec_idx"]

        if rec_idx not in best_by_section or score > best_by_section[rec_idx]["score"]:
            rec = memo_records[rec_idx].copy()
            rec["score"] = float(score)
            rec["matched_text"] = m["text"]
            best_by_section[rec_idx] = rec

    results = sorted(
        best_by_section.values(),
        key=lambda x: x["score"],
        reverse=True,
    )

    return results[:k]


def evidence_to_sections(evidence: list[str]) -> set[int]:
    """
    Convert evidence turn ids like D1:3, D1:8, D3:9 into section ids: {1, 3}.
    """
    sections = set()

    for ev in evidence:
        match = re.search(r"D\s*(\d+)", str(ev), flags=re.IGNORECASE)
        if match:
            sections.add(int(match.group(1)))

    return sections


def retrieved_to_sections(top_sections: list[dict]) -> set[int]:
    """
    Convert retrieved memo records into section ids.
    Expected session_id format: session_1, session_2, ...
    Fallback: infer from turn_ids like D1:3.
    """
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
    gold_sections = evidence_to_sections(evidence)
    retrieved_sections = retrieved_to_sections(top_sections)

    matched_sections = gold_sections & retrieved_sections

    return {
        "gold_sections": sorted(gold_sections),
        "retrieved_sections": sorted(retrieved_sections),
        "matched_sections": sorted(matched_sections),
        "hit_at_k": len(matched_sections) > 0,
        "section_recall_at_k": (
            len(matched_sections) / len(gold_sections)
            if gold_sections else None
        ),
    }

# ────────────────────────────────────────────────────────────────────────────
# 4. (Skeleton) Fine-grained turn retrieval within retrieved sections
# ────────────────────────────────────────────────────────────────────────────

def find_matching_turns(
    question: str,
    expected_evidence: list[str],
    retrieved_sections: list[dict],
) -> list[str]:
    """
    SKELETON – Step 4 (not executed yet).
    
    Iterate over each retrieved section (memo_record) and search for
    dialogue turns that match the expected evidence IDs or are semantically
    similar to the question.

    Args:
        question:           The QA question string.
        expected_evidence:  Ground-truth dia_ids (e.g. ["D8:6", "D9:17"]).
        retrieved_sections: List of memo records from retrieve_top_k().

    Returns:
        List of matched dia_ids found within the retrieved sections.
    """
    matched = []

    for section in retrieved_sections:
        turn_ids = section.get("turn_ids", [])
        # TODO: embed each turn individually and compare against question embedding
        # TODO: or string-match turn_ids against expected_evidence
        # TODO: return matched dia_ids
        _ = turn_ids  # placeholder

    return matched  # currently empty


# ────────────────────────────────────────────────────────────────────────────
# Main orchestrator
# ────────────────────────────────────────────────────────────────────────────

def run_pipeline(
    locomo_path: str,
    output_dir: str = "output",
    top_k: int = 3,
    max_samples: int | None = None,
    env_path: str = ".env",
    api_delay: float = 0.5,
):
    """
    Full pipeline runner.

    Args:
        locomo_path:  Path to the LOCOMO JSON file.
        output_dir:   Directory to store memos and embeddings.
        top_k:        Number of top sections to retrieve per question.
        max_samples:  Limit how many LOCOMO samples to process (None = all).
        env_path:     Path to .env file with GROK_API_KEYS.
        api_delay:    Seconds to sleep between Grok API calls.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load API keys ────────────────────────────────────────────────────
    keys        = load_api_keys(env_path)
    key_manager = RoundRobinKeyManager(keys)
    print(f"[INFO] Loaded {len(keys)} Grok API key(s) (round-robin).")

    # ── Load LOCOMO data ─────────────────────────────────────────────────
    print(f"[INFO] Loading LOCOMO from: {locomo_path}")
    with open(locomo_path, "r", encoding="utf-8") as f:
        locomo_data = json.load(f)

    # LOCOMO can be a list of samples or a dict; normalise
    if isinstance(locomo_data, dict):
        samples = [locomo_data]
    elif isinstance(locomo_data, list):
        samples = locomo_data
    else:
        raise ValueError("Unexpected LOCOMO format.")

    if max_samples is not None:
        samples = samples[:max_samples]

    print(f"[INFO] Processing {len(samples)} sample(s).\n")

    all_results = []

    for sample in samples:
        sample_id = sample.get("sample_id", "unknown")
        print(f"━━━ Sample: {sample_id} ━━━")

        # ── STEP 1: Create memos ─────────────────────────────────────────
        print("[STEP 1] Creating MemoChat memos via Grok API ...")
        # memo_records = process_sample(sample, key_manager, out_dir, delay=api_delay)

        memo_file = out_dir / f"memos_{sample_id}.json"

        if not memo_file.exists():
            raise FileNotFoundError(
                f"Không thấy memo đã lưu: {memo_file}. "
                "Hãy chạy bước tạo memo trước."
            )

        print(f"[STEP 1] Loading saved memos from {memo_file.name} ...")
        memo_records = json.loads(memo_file.read_text(encoding="utf-8"))


        # ── STEP 2: Embed memos ──────────────────────────────────────────
        print("[STEP 2] Embedding memos with all-MiniLM-L6-v2 ...")

        #--------------ver2-----
        # embeddings, embedding_meta = embed_and_save_multi(memo_records, sample_id, out_dir)

        emb_file = out_dir / f"embeddings_multi_{sample_id}.npy"
        meta_file = out_dir / f"embeddings_multi_{sample_id}_meta.json"

        embeddings = np.load(emb_file)
        embedding_meta = json.loads(meta_file.read_text(encoding="utf-8"))

#----bm25-------
        print(f"[INFO] Building BM25 Index for sample {sample_id}...")
        corpus_tokens = [tokenize_text(m["text"]) for m in embedding_meta]
        bm25_index = BM25Okapi(corpus_tokens)

        # ── STEP 2b: Load QA pairs ───────────────────────────────────────
        qa_pairs = sample.get("qa", [])
        print(f"[INFO] {len(qa_pairs)} QA pair(s) found for sample {sample_id}.\n")

        for i, qa in enumerate(qa_pairs):
            question = qa.get("question", "")
            answer   = qa.get("answer", "")
            evidence = qa.get("evidence", [])
            category = qa.get("category", -1)

            print(f"  Q{i+1} [{category}]: {question}")
            print(f"  Expected answer  : {answer}")
            print(f"  Expected evidence: {evidence}")

            # ── STEP 3: Retrieve top-K sections ─────────────────────────
            # top_sections = retrieve_top_k(question, memo_records, embeddings, k=top_k)
            # Reanked
            # candidate_sections = retrieve_top_k_multi(
            #     question,
            #     memo_records,
            #     embeddings,
            #     embedding_meta,
            #     k=10,
            # )

            candidate_sections = retrieve_hybrid_multi(
                question=question,
                memo_records=memo_records,
                embeddings=embeddings,
                meta=embedding_meta,
                bm25_index=bm25_index,  # Truyền index vào đây
                k_vector=10,
                k_bm25=10
            )
            reranked_sections = rerank_sections(question, candidate_sections)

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


            # ── STEP 4 (skeleton): Fine-grained turn matching ────────────
            # matched_turns = find_matching_turns(question, evidence, top_sections)
            # (Not executed yet — skeleton only)
            print("  [STEP 4] Fine-grained turn retrieval: SKELETON (not yet active)\n")

            all_results.append(
                {
                    "sample_id":    sample_id,
                    "question":     question,
                    "answer":       answer,
                    "evidence":     evidence,
                    "category":     category,
                    "eval": eval_result,
                    "retrieved":    [
                        {
                            "session_id": s["session_id"],
                            "date_time":  s["date_time"],
                            "score":      s["score"],
                        }
                        for s in top_sections
                    ],
                }
            )

    # ── Save evaluation results ───────────────────────────────────────────
    results_file = out_dir / "retrieval_results.json"
    results_file.write_text(json.dumps(all_results, ensure_ascii=False, indent=2))
    print(f"\n[DONE] Results saved to {results_file}")


# ────────────────────────────────────────────────────────────────────────────
# CLI entry point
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
        help="Path to .env file containing GROK_API_KEYS. (default: .env)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Seconds to wait between Grok API calls. (default: 0.5)",
    )

    args = parser.parse_args()
    run_pipeline(
        locomo_path=args.locomo_path,
        output_dir=args.output_dir,
        top_k=args.top_k,
        max_samples=args.max_samples,
        env_path=args.env,
        api_delay=args.delay,
    )
