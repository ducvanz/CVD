import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any


def safe_divide(numerator: float, denominator: float) -> float:
    return float(numerator) / denominator if denominator else 0.0


def evaluate_item(item: dict[str, Any]) -> dict[str, Any]:
    eval_data = item.get("eval", {})
    gold = set(eval_data.get("gold_sections", []))
    retrieved = set(eval_data.get("retrieved_sections", []))
    matched = gold & retrieved

    # Hit Rate: Có ít nhất 1 gold section nằm trong retrieved -> LLM có cơ hội trả lời đúng (100%)
    hit = 1.0 if len(matched) > 0 else 0.0

    # Full Match: Lấy được TOÀN BỘ gold sections (không bỏ sót mảnh thông tin nào)
    full_match = 1.0 if len(matched) == len(gold) and len(gold) > 0 else 0.0

    # Recall: Tỉ lệ phần trăm gold sections được tìm thấy (ví dụ có 2 gold, tìm được 1 -> 0.5)
    recall = safe_divide(len(matched), len(gold))

    return {
        "sample_id": item.get("sample_id"),
        "question": item.get("question"),
        "gold_sections": sorted(gold),
        "retrieved_sections": sorted(retrieved),
        "matched_sections": sorted(matched),
        "is_hit": hit == 1.0,
        "is_full_match": full_match == 1.0,
        "hit_score": hit,
        "full_match_score": full_match,
        "recall": recall,
    }


def load_results(path: Path) -> list[dict[str, Any]]:
    # Thử đọc bằng utf-8 trước (chuẩn), nếu lỗi thì fallback về cp1252
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError:
        data = json.loads(path.read_text(encoding="cp1252"))

    if isinstance(data, list):
        return data

    if isinstance(data, dict) and isinstance(data.get("items"), list):
        return data["items"]

    raise ValueError("Input JSON must be a list or a dict with an 'items' list.")


def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
    evaluated = [evaluate_item(item) for item in items]
    total_questions = len(evaluated)

    if total_questions == 0:
        return {"total_questions": 0, "metrics": {}}

    total_hits = sum(item["hit_score"] for item in evaluated)
    total_full_matches = sum(item["full_match_score"] for item in evaluated)

    # Tính toán các chỉ số trung bình toàn tập dữ liệu
    hit_rate = safe_divide(total_hits, total_questions)
    full_match_rate = safe_divide(total_full_matches, total_questions)
    avg_recall = mean(item["recall"] for item in evaluated)

    return {
        "total_questions": total_questions,
        "metrics": {
            "hit_rate": hit_rate,
            "full_match_rate": full_match_rate,
            "avg_recall": avg_recall,
            "total_hits": int(total_hits),
            "total_full_matches": int(total_full_matches)
        },
        "items": evaluated,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Retrieval performance based on Hit Rate and Recall."
    )
    parser.add_argument("input_json", type=Path)
    parser.add_argument(
        "--output_json",
        type=Path,
        default=None,
        help="Optional path to save detailed metrics JSON.",
    )
    args = parser.parse_args()

    items = load_results(args.input_json)
    result = summarize(items)

    metrics = result.get("metrics", {})
    
    print("=" * 50)
    print("📊 KẾT QUẢ ĐÁNH GIÁ RETRIEVAL RAG")
    print("=" * 50)
    print(f"Tổng số câu hỏi    : {result['total_questions']}")
    print("-" * 50)
    print(f"✅ Hit Rate         : {metrics.get('hit_rate', 0) * 100:.2f}% "
          f"({metrics.get('total_hits')}/{result['total_questions']} câu có chứa đáp án)")
    print(f"🎯 Full Match Rate  : {metrics.get('full_match_rate', 0) * 100:.2f}% "
          f"({metrics.get('total_full_matches')}/{result['total_questions']} câu thu đủ toàn bộ đáp án)")
    print(f"📈 Average Recall   : {metrics.get('avg_recall', 0) * 100:.2f}%")
    print("=" * 50)

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        # Lọc bỏ bớt các trường phụ trước khi lưu JSON để file gọn gàng
        for item in result["items"]:
            item.pop("hit_score", None)
            item.pop("full_match_score", None)
            
        args.output_json.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"📁 Đã lưu file chi tiết tại: {args.output_json}")


if __name__ == "__main__":
    main()