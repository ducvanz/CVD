"""
Compression-Centric RAG Pipeline for LOCOMO Evaluation
=======================================================
Pipeline:
  Step 1 - Load LOCOMO data, call Gemini API (round-robin) to create MemoChat memos per session.
           Save memos to memos_<sample_id>.json
  Step 2 - Embed memos with all-MiniLM-L6-v2, save embeddings. Then load QA pairs.
           Embed each question and retrieve top-3 matching sections.
  Step 3 - Print IDs of the top-3 matching sections.
  Step 4 - (Skeleton) Iterate over retrieved sections to find matching dialogue turns.
"""

import os
import re
import json
import time
import math
import argparse
import requests
import numpy as np
from pathlib import Path
from typing import Any


# ────────────────────────────────────────────────────────────────────────────
# 0. Load Gemini API keys from .env (round-robin)
# ────────────────────────────────────────────────────────────────────────────

def load_api_keys(env_path: str = ".env") -> list[str]:
    """Read Gemini API keys from environment or .env file."""
    # Check GEMINI_API_KEYS (multiple keys, comma/semicolon/space separated)
    keys_raw = os.getenv("GEMINI_API_KEYS")
    if keys_raw:
        keys = [k.strip() for k in re.split(r"[;,\s]+", keys_raw) if k.strip()]
        if keys:
            return keys

    # Check single GEMINI_API_KEY
    single_key = os.getenv("GEMINI_API_KEY")
    if single_key:
        return [single_key.strip()]

    # Fall back to .env file
    env_file = Path(env_path)
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            name, value = line.split("=", 1)
            name = name.strip()
            value = value.strip().strip('"').strip("'")

            if name == "GEMINI_API_KEYS":
                keys = [k.strip() for k in re.split(r"[;,\s]+", value) if k.strip()]
                if keys:
                    return keys

            if name == "GEMINI_API_KEY" and value:
                return [value]

    raise ValueError(
        "No Gemini API keys found. Add GEMINI_API_KEY=... or "
        "GEMINI_API_KEYS=key1,key2,... to your .env file."
    )


def load_model_name(env_path: str = ".env") -> str:
    """Read Gemini model name from environment or .env file."""
    # Check environment variable first
    model = os.getenv("GEMINI_MODEL")
    if model:
        return model.strip()

    # Fall back to .env file
    env_file = Path(env_path)
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            name = name.strip()
            value = value.strip().strip('"').strip("'")
            if name == "GEMINI_MODEL" and value:
                return value

    # Default model
    return "gemini-2.0-flash"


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
# 1. Gemini API call to create a MemoChat memo for one session
# ────────────────────────────────────────────────────────────────────────────

# Model name loaded at runtime (see run_pipeline)
GEMINI_MODEL: str = "gemini-2.0-flash"  # overridden by .env / GEMINI_MODEL env var

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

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


def build_session_text(session_turns: list[dict]) -> str:
    """Convert a list of dialogue turns into a readable transcript."""
    lines = []
    for turn in session_turns:
        speaker = turn.get("speaker", "Unknown")
        text    = turn.get("text", "")
        dia_id  = turn.get("dia_id", "")
        lines.append(f"[{dia_id}] {speaker}: {text}")
    return "\n".join(lines)


def call_gemini_memo(
    session_text: str,
    key_manager: RoundRobinKeyManager,
    model: str = GEMINI_MODEL,
    max_retries: int = 10,
) -> dict:
    """
    Call Gemini REST API to summarize a session into a MemoChat memo.
    Uses google-generativeai SDK if available, otherwise falls back to raw REST.
    """
    prompt = (
        f"{MEMO_SYSTEM_PROMPT}\n\n"
        f"Create a structured memo for this conversation:\n\n{session_text}"
    )

    for attempt in range(max_retries):
        api_key = key_manager.next()

        try:
            # ── Preferred: google-generativeai SDK ───────────────────────
            try:
                import google.generativeai as genai

                genai.configure(api_key=api_key)
                gemini_model = genai.GenerativeModel(
                    model_name=model,
                    generation_config=genai.types.GenerationConfig(
                        temperature=0.2,
                        max_output_tokens=512,
                    ),
                )
                response = gemini_model.generate_content(prompt)
                raw = response.text

            # ── Fallback: raw REST call ──────────────────────────────────
            except ImportError:
                url = f"{GEMINI_API_BASE}/{model}:generateContent?key={api_key}"
                payload = {
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {
                        "temperature": 0.2,
                        "maxOutputTokens": 512,
                    },
                }
                resp = requests.post(url, json=payload, timeout=60)
                resp.raise_for_status()
                data = resp.json()
                raw = (
                    data["candidates"][0]["content"]["parts"][0]["text"]
                )

            if not raw:
                raise ValueError("Gemini returned empty content.")

            memo = json.loads(_strip_json_fence(raw))
            return memo

        except Exception as e:
            print(f"  [WARN] Gemini attempt {attempt + 1}/{max_retries} failed: {e}")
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
    model: str = GEMINI_MODEL,
    delay: float = 0.5,
) -> list[dict]:
    """
    Step 1: For each session in a sample, call Gemini to create a memo.
    Saves memos_<sample_id>.json in output_dir.
    Returns the list of memo records.
    """
    sample_id = sample.get("sample_id", "unknown")
    out_file  = output_dir / f"memos_{sample_id}.json"

    # Skip if already done
    if out_file.exists():
        print(f"  [SKIP] {out_file.name} already exists.")
        return json.loads(out_file.read_text())

    sessions     = extract_sessions(sample)
    memo_records = []

    for sess in sessions:
        print(f"  Processing {sample_id} / {sess['session_id']} ...")
        session_text = build_session_text(sess["turns"])
        memo_data    = call_gemini_memo(session_text, key_manager, model=model)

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

    out_file.write_text(json.dumps(memo_records, ensure_ascii=False, indent=2))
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
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedder


def memo_to_text(record: dict) -> str:
    """Combine memo fields into a single string for embedding."""
    memo = record.get("memo", {})
    parts = [
        memo.get("topic", ""),
        memo.get("summary", ""),
        " ".join(memo.get("key_entities", [])),
        " ".join(memo.get("key_events", [])),
    ]
    return " | ".join(p for p in parts if p)


def embed_and_save(
    memo_records: list[dict],
    sample_id: str,
    output_dir: Path,
) -> tuple[np.ndarray, list[dict]]:
    """
    Step 2a: Embed memos and save as .npy alongside the JSON.
    Returns (embeddings, memo_records).
    """
    emb_file = output_dir / f"embeddings_{sample_id}.npy"

    if emb_file.exists():
        embeddings = np.load(str(emb_file))
        print(f"  [SKIP] Embeddings for {sample_id} already exist.")
        return embeddings, memo_records

    embedder   = get_embedder()
    texts      = [memo_to_text(r) for r in memo_records]
    embeddings = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    np.save(str(emb_file), embeddings)
    print(f"  [SAVED] {emb_file.name}  shape={embeddings.shape}")
    return embeddings, memo_records


# ────────────────────────────────────────────────────────────────────────────
# 3. Retrieval: top-K sections for a question
# ────────────────────────────────────────────────────────────────────────────

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity between query vector a and matrix b."""
    # Both are already L2-normalized → dot product = cosine similarity
    return b @ a


def retrieve_top_k(
    question: str,
    memo_records: list[dict],
    embeddings: np.ndarray,
    k: int = 3,
) -> list[dict]:
    """
    Embed the question, compute cosine similarity with all memo embeddings,
    return the top-k memo records with their scores.
    """
    embedder  = get_embedder()
    q_vec     = embedder.encode([question], normalize_embeddings=True)[0]
    scores    = cosine_similarity(q_vec, embeddings)
    top_k_idx = np.argsort(scores)[::-1][:k]

    results = []
    for idx in top_k_idx:
        rec = memo_records[idx].copy()
        rec["score"] = float(scores[idx])
        results.append(rec)
    return results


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
        env_path:     Path to .env file with GEMINI_API_KEY(S) and GEMINI_MODEL.
        api_delay:    Seconds to sleep between Gemini API calls.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load API keys & model name ────────────────────────────────────────
    keys        = load_api_keys(env_path)
    key_manager = RoundRobinKeyManager(keys)
    model_name  = load_model_name(env_path)
    print(f"[INFO] Loaded {len(keys)} Gemini API key(s) (round-robin).")
    print(f"[INFO] Using Gemini model: {model_name}")

    # ── Load LOCOMO data ──────────────────────────────────────────────────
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

        # ── STEP 1: Create memos ──────────────────────────────────────────
        print("[STEP 1] Creating MemoChat memos via Gemini API ...")
        memo_records = process_sample(
            sample, key_manager, out_dir, model=model_name, delay=api_delay
        )

        # ── STEP 2: Embed memos ───────────────────────────────────────────
        print("[STEP 2] Embedding memos with all-MiniLM-L6-v2 ...")
        embeddings, memo_records = embed_and_save(memo_records, sample_id, out_dir)

        # ── STEP 2b: Load QA pairs ────────────────────────────────────────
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

            # ── STEP 3: Retrieve top-K sections ───────────────────────────
            top_sections = retrieve_top_k(question, memo_records, embeddings, k=top_k)

            print(f"  [STEP 3] Top-{top_k} retrieved sections:")
            for rank, sec in enumerate(top_sections, 1):
                print(
                    f"    #{rank}  session={sec['session_id']}  "
                    f"date={sec['date_time']}  "
                    f"score={sec['score']:.4f}  "
                    f"turns={sec['turn_ids'][:5]}"
                    f"{'...' if len(sec['turn_ids']) > 5 else ''}"
                )

            # ── STEP 4 (skeleton): Fine-grained turn matching ─────────────
            # matched_turns = find_matching_turns(question, evidence, top_sections)
            # (Not executed yet — skeleton only)
            print("  [STEP 4] Fine-grained turn retrieval: SKELETON (not yet active)\n")

            all_results.append(
                {
                    "sample_id": sample_id,
                    "question":  question,
                    "answer":    answer,
                    "evidence":  evidence,
                    "category":  category,
                    "retrieved": [
                        {
                            "session_id": s["session_id"],
                            "date_time":  s["date_time"],
                            "score":      s["score"],
                            "turn_ids":   s["turn_ids"],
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
        description="Compression-Centric RAG pipeline for LOCOMO evaluation (Gemini backend)."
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
        help="Path to .env file containing GEMINI_API_KEY(S) and GEMINI_MODEL. (default: .env)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Seconds to wait between Gemini API calls. (default: 0.5)",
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