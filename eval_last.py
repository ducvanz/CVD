"""
Chạy:
  python evaluate_rewrite.py results/retrieval_results.json
  python evaluate_rewrite.py results/retrieval_results.json --output results/evaluated.json
  python evaluate_rewrite.py results/retrieval_results.json --env .env --delay 0.3
"""

import os
import re
import json
import time
import argparse
from pathlib import Path


# ────────────────────────────────────────────────────────────────────────────
# Load Groq API keys  (logic giống pipeline chính)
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
            name  = name.strip()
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


class RoundRobinKeyManager:
    def __init__(self, keys: list[str]):
        self.keys   = keys
        self._index = 0

    def next(self) -> str:
        key = self.keys[self._index % len(self.keys)]
        self._index += 1
        return key


# ────────────────────────────────────────────────────────────────────────────
# Groq scoring
# ────────────────────────────────────────────────────────────────────────────

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

SCORE_SYSTEM_PROMPT = """You are an expert in natural language processing and query evaluation.

Your task is to score how accurately a REWRITTEN QUESTION resolves pronoun/ambiguity compared to the ORIGINAL (ground-truth) question.

Scoring rubric (0–100):
  90–100 : Rewrite is semantically identical to original; all pronouns/vague references correctly resolved.
  70–89  : Rewrite is mostly correct; minor wording differences but same meaning and referents.
  50–69  : Rewrite partially resolves the ambiguity but has incorrect or missing referents.
  20–49  : Rewrite attempts disambiguation but gets the main referent wrong.
  0–19   : Rewrite fails entirely — unresolved pronouns, wrong subject, or changes the question meaning.

Return ONLY valid JSON, no markdown, no preamble:
{
  "score": <integer 0-100>,
  "reason": "<one sentence explaining the score>"
}"""


def _strip_json_fence(raw: str) -> str:
    raw = raw.strip()
    if not raw.startswith("```"):
        return raw
    raw = raw.split("```", 2)[1].strip()
    if raw.lower().startswith("json"):
        raw = raw[4:].strip()
    return raw


def score_rewrite(
    ambiguous_query: str,
    rewritten_query: str,
    original_question: str,
    key_manager: RoundRobinKeyManager,
    max_retries: int = 5,
) -> dict:
    """
    Gọi Groq để chấm điểm rewritten_query so với original_question.
    Trả về {"score": int, "reason": str} hoặc {"score": None, "reason": "error"}.
    """
    try:
        from groq import Groq
    except ImportError as e:
        raise ImportError("groq package not installed. Run: pip install groq") from e

    user_prompt = (
        f"AMBIGUOUS QUESTION (input):\n{ambiguous_query}\n\n"
        f"REWRITTEN QUESTION (to evaluate):\n{rewritten_query}\n\n"
        f"ORIGINAL QUESTION (ground truth):\n{original_question}\n\n"
        f"Score the rewritten question:"
    )

    for attempt in range(max_retries):
        api_key = key_manager.next()
        client  = Groq(api_key=api_key)
        try:
            response = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": SCORE_SYSTEM_PROMPT},
                    {"role": "user",   "content": user_prompt},
                ],
                temperature=0.0,
                max_tokens=128,
            )
            raw = response.choices[0].message.content
            if not raw:
                raise ValueError("Empty response from Groq.")

            parsed = json.loads(_strip_json_fence(raw))
            score  = int(parsed.get("score", 0))
            reason = str(parsed.get("reason", ""))
            # Clamp
            score  = max(0, min(100, score))
            return {"score": score, "reason": reason}

        except Exception as e:
            print(f"    [WARN] Groq attempt {attempt + 1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(10)

    return {"score": None, "reason": "All retries exhausted."}


# ────────────────────────────────────────────────────────────────────────────
# Skip logic
# ────────────────────────────────────────────────────────────────────────────

def should_skip(item: dict) -> tuple[bool, str]:
    """
    Trả về (True, lý_do) nếu câu cần bỏ qua, ngược lại (False, "").
    """
    ambiguous  = (item.get("ambiguous_query") or "").strip()
    rewritten  = (item.get("rewritten_query") or "").strip()
    original   = (item.get("original_question") or "").strip()

    if not rewritten:
        return True, "rewritten_query trống"

    if rewritten.lower() == ambiguous.lower():
        return True, "rewritten_query không thay đổi so với ambiguous_query (rewrite thất bại)"

    if rewritten.lower() == original.lower():
        return True, "rewritten_query trùng nguyên văn với original_question (trivial / không cần đánh giá)"

    return False, ""


# ────────────────────────────────────────────────────────────────────────────
# Summary helpers
# ────────────────────────────────────────────────────────────────────────────

def build_summary(evaluated_items: list[dict]) -> dict:
    total     = len(evaluated_items)
    skipped   = sum(1 for x in evaluated_items if x.get("skipped"))
    evaluated = total - skipped

    scores = [
        x["score"]
        for x in evaluated_items
        if not x.get("skipped") and x.get("score") is not None
    ]

    avg_score = round(sum(scores) / len(scores), 2) if scores else None

    # Phân phối điểm theo bucket
    buckets = {"0-20": 0, "21-40": 0, "41-60": 0, "61-80": 0, "81-100": 0}
    for s in scores:
        if s <= 20:
            buckets["0-20"] += 1
        elif s <= 40:
            buckets["21-40"] += 1
        elif s <= 60:
            buckets["41-60"] += 1
        elif s <= 80:
            buckets["61-80"] += 1
        else:
            buckets["81-100"] += 1

    return {
        "total":              total,
        "evaluated":          evaluated,
        "skipped":            skipped,
        "average_score":      avg_score,
        "score_distribution": buckets,
    }


# ────────────────────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────────────────────

def run_evaluation(
    input_path: str,
    output_path: str | None = None,
    env_path: str = ".env",
    api_delay: float = 0.5,
):
    input_file  = Path(input_path)
    output_file = Path(output_path) if output_path else input_file.parent / "evaluated_results.json"

    # Load input — thử nhiều encoding để tránh lỗi trên Windows
    print(f"[INFO] Loading results from: {input_file}")
    raw_bytes = input_file.read_bytes()
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            items: list[dict] = json.loads(raw_bytes.decode(enc))
            print(f"[INFO] File đọc thành công với encoding: {enc}")
            break
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    else:
        raise ValueError(f"Không thể đọc file {input_file} với bất kỳ encoding nào đã thử.")
    print(f"[INFO] {len(items)} item(s) loaded.\n")

    # Load API keys
    keys        = load_api_keys(env_path)
    key_manager = RoundRobinKeyManager(keys)
    print(f"[INFO] Loaded {len(keys)} Groq API key(s).\n")

    evaluated_items = []

    for i, item in enumerate(items):
        sample_id  = item.get("sample_id", "?")
        qa_index   = item.get("qa_index", i)
        ambiguous  = item.get("ambiguous_query", "")
        rewritten  = item.get("rewritten_query", "")
        original   = item.get("original_question", "")

        print(f"[{i+1}/{len(items)}] sample={sample_id} qa_index={qa_index}")
        print(f"  Ambiguous : {ambiguous}")
        print(f"  Rewritten : {rewritten}")
        print(f"  Original  : {original}")

        skip, skip_reason = should_skip(item)

        result = item.copy()

        if skip:
            print(f"  → SKIP: {skip_reason}\n")
            result["skipped"]    = True
            result["skip_reason"] = skip_reason
            result["score"]      = None
            result["score_reason"] = None
        else:
            scored = score_rewrite(
                ambiguous_query=ambiguous,
                rewritten_query=rewritten,
                original_question=original,
                key_manager=key_manager,
            )
            result["skipped"]      = False
            result["skip_reason"]  = None
            result["score"]        = scored["score"]
            result["score_reason"] = scored["reason"]
            print(f"  → Score: {scored['score']}/100 — {scored['reason']}\n")
            time.sleep(api_delay)

        evaluated_items.append(result)

    # Build summary
    summary = build_summary(evaluated_items)
    print("=" * 60)
    print(f"[SUMMARY]")
    print(f"  Total items : {summary['total']}")
    print(f"  Evaluated   : {summary['evaluated']}")
    print(f"  Skipped     : {summary['skipped']}")
    print(f"  Avg score   : {summary['average_score']}")
    print(f"  Distribution: {summary['score_distribution']}")
    print("=" * 60)

    # Save output — list + _summary object ở cuối
    output_data = evaluated_items + [{"_summary": summary}]
    output_file.write_text(
        json.dumps(output_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n[DONE] Saved to {output_file}")


# ────────────────────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Đánh giá độ chính xác rewritten_query bằng Groq LLM."
    )
    parser.add_argument(
        "input_path",
        help="Path đến file retrieval_results.json (output của rag_pipeline.py).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Path lưu file kết quả đánh giá. Mặc định: evaluated_results.json cùng thư mục.",
    )
    parser.add_argument(
        "--env",
        default=".env",
        help="Path đến .env file chứa GROQ_API_KEY(S). (default: .env)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Giây chờ giữa các lần gọi Groq API. (default: 0.5)",
    )

    args = parser.parse_args()
    run_evaluation(
        input_path=args.input_path,
        output_path=args.output,
        env_path=args.env,
        api_delay=args.delay,
    )