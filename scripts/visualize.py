#!/usr/bin/env python3
"""
Visualize LOCOMO statistics from a JSON report.

Usage:
    python visualize_locomo_stats.py --json path/to/locomo_stats.json --outdir locomo_figures

You can also set JSON_PATH below and run:
    python visualize_locomo_stats.py
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


JSON_PATH = "scripts/results.json"  
DEFAULT_OUTDIR = "locomo_figures"


def natural_key(value: str) -> list[Any]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", str(value))]


def load_report(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_stat(report: dict[str, Any], key: str, field: str, default: float = 0) -> float:
    value = report.get(key, {})
    if isinstance(value, dict):
        return value.get(field, default)
    return default


def extract_conversation_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Returns one row per conversation/sample.

    Works best when the report contains either:
    - per_sample / sample_summaries entries, or
    - detailed_sessions entries like the JSON shown in the prompt.
    """
    rows_by_id: dict[str, dict[str, Any]] = {}

    for key in ("per_sample", "sample_summaries", "conversation_summaries"):
        entries = report.get(key)
        if not isinstance(entries, list):
            continue
        for idx, item in enumerate(entries, start=1):
            if not isinstance(item, dict):
                continue
            sample_id = str(
                item.get("sample_id")
                or item.get("conversation_id")
                or item.get("id")
                or f"sample_{idx}"
            )
            rows_by_id.setdefault(sample_id, {"sample_id": sample_id})
            rows_by_id[sample_id].update(
                {
                    "turns": item.get("turns", item.get("turn_count", item.get("total_turns"))),
                    "qas": item.get("qas", item.get("qa_count", item.get("total_qas"))),
                    "sessions": item.get("sessions", item.get("session_count", item.get("total_sessions"))),
                    "words": item.get("words", item.get("total_words")),
                    "chars": item.get("chars", item.get("total_chars")),
                }
            )
            cat_counts = first_dict(
                item,
                ("qa_category_counts", "category_counts", "qas_by_category", "qa_categories"),
            )
            if cat_counts:
                rows_by_id[sample_id]["qa_category_counts"] = cat_counts

    detailed = report.get("detailed_sessions")
    if isinstance(detailed, list):
        for idx, item in enumerate(detailed, start=1):
            if not isinstance(item, dict):
                continue
            sample_id = str(item.get("sample_id") or f"sample_{idx}")
            sessions = item.get("sessions", [])
            if not isinstance(sessions, list):
                sessions = []

            turns = sum(safe_number(s.get("turn_count")) for s in sessions if isinstance(s, dict))
            words = sum(safe_number(s.get("words")) for s in sessions if isinstance(s, dict))
            chars = sum(safe_number(s.get("chars")) for s in sessions if isinstance(s, dict))

            rows_by_id.setdefault(sample_id, {"sample_id": sample_id})
            rows_by_id[sample_id].update(
                {
                    "turns": rows_by_id[sample_id].get("turns") or turns,
                    "sessions": rows_by_id[sample_id].get("sessions") or len(sessions),
                    "words": rows_by_id[sample_id].get("words") or words,
                    "chars": rows_by_id[sample_id].get("chars") or chars,
                }
            )

    by_sample_cats = report.get("qa_category_counts_by_sample")
    if isinstance(by_sample_cats, dict):
        for sample_id, counts in by_sample_cats.items():
            if isinstance(counts, dict):
                rows_by_id.setdefault(str(sample_id), {"sample_id": str(sample_id)})
                rows_by_id[str(sample_id)]["qa_category_counts"] = counts
                rows_by_id[str(sample_id)]["qas"] = sum(safe_number(v) for v in counts.values())

    rows = list(rows_by_id.values())
    rows.sort(key=lambda row: natural_key(row["sample_id"]))
    return rows


def first_dict(parent: dict[str, Any], keys: tuple[str, ...]) -> dict[str, float] | None:
    for key in keys:
        value = parent.get(key)
        if isinstance(value, dict):
            return {str(k): safe_number(v) for k, v in value.items()}
    return None


def safe_number(value: Any) -> float:
    try:
        if value is None:
            return 0
        return float(value)
    except (TypeError, ValueError):
        return 0


def style_axes(ax: plt.Axes, title: str, ylabel: str | None = None) -> None:
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_current(outdir: Path, filename: str) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / filename
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def plot_overview(report: dict[str, Any], rows: list[dict[str, Any]], outdir: Path) -> None:
    total_sessions = sum(safe_number(row.get("sessions")) for row in rows)
    if not total_sessions:
        total_sessions = get_stat(report, "sessions_per_sample", "mean") * report.get("total_samples", 0)

    cards = [
        ("Cuoc hoi thoai", report.get("total_samples", len(rows))),
        ("Luot thoai", report.get("total_turns", sum(safe_number(r.get("turns")) for r in rows))),
        ("QA pairs", report.get("total_qas", sum(safe_number(r.get("qas")) for r in rows))),
        ("Sessions", int(total_sessions) if total_sessions else "NA"),
        ("Mean words/turn", round(get_stat(report, "words_per_turn", "mean"), 2)),
        ("Mean chars/turn", round(get_stat(report, "chars_per_turn", "mean"), 2)),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(11, 5.8))
    fig.suptitle("LOCOMO Dataset Overview", fontsize=15, fontweight="bold")
    for ax, (label, value) in zip(axes.flat, cards):
        ax.set_facecolor("#f7f7f7")
        for spine in ax.spines.values():
            spine.set_color("#dddddd")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0.5, 0.60, str(value), ha="center", va="center", fontsize=22, fontweight="bold")
        ax.text(0.5, 0.33, label, ha="center", va="center", fontsize=11, color="#444444")
    save_current(outdir, "01_overview_kpi.png")


def plot_conversation_volume(rows: list[dict[str, Any]], outdir: Path) -> None:
    if not rows:
        print("Skipped conversation volume: no per-conversation rows found.")
        return

    labels = [row["sample_id"] for row in rows]
    turns = [safe_number(row.get("turns")) for row in rows]
    sessions = [safe_number(row.get("sessions")) for row in rows]
    words = [safe_number(row.get("words")) for row in rows]
    chars = [safe_number(row.get("chars")) for row in rows]

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    axes[0].bar(labels, turns, color="#3b7ddd")
    style_axes(axes[0], "So luot thoai theo tung cuoc hoi thoai", "Turns")

    axes[1].bar(labels, sessions, color="#52a568")
    style_axes(axes[1], "So session theo tung cuoc hoi thoai", "Sessions")

    axes[2].bar(labels, words, color="#d88c2d", label="Words")
    ax2 = axes[2].twinx()
    ax2.plot(labels, chars, color="#6d4bc2", marker="o", linewidth=2, label="Chars")
    axes[2].set_ylabel("Words")
    ax2.set_ylabel("Chars")
    style_axes(axes[2], "Dung luong van ban theo tung cuoc hoi thoai")
    axes[2].tick_params(axis="x", rotation=35)

    lines, line_labels = axes[2].get_legend_handles_labels()
    lines2, line_labels2 = ax2.get_legend_handles_labels()
    axes[2].legend(lines + lines2, line_labels + line_labels2, loc="upper left")
    save_current(outdir, "02_conversation_volume.png")


def plot_qa_global(report: dict[str, Any], outdir: Path) -> None:
    counts = report.get("qa_category_counts")
    if not isinstance(counts, dict) or not counts:
        print("Skipped global QA category chart: qa_category_counts missing.")
        return

    labels = sorted(counts.keys(), key=natural_key)
    values = [safe_number(counts[label]) for label in labels]

    fig, ax = plt.subplots(figsize=(8.5, 5))
    bars = ax.bar(labels, values, color="#4d9de0")
    style_axes(ax, "Tong so cau hoi theo danh muc", "QA count")
    ax.tick_params(axis="x", rotation=25)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{int(value)}", ha="center", va="bottom")
    save_current(outdir, "03_qa_category_global.png")


def plot_qa_by_conversation(rows: list[dict[str, Any]], outdir: Path) -> None:
    rows_with_cats = [row for row in rows if isinstance(row.get("qa_category_counts"), dict)]
    if not rows_with_cats:
        print(
            "Skipped QA-by-conversation chart: add qa_category_counts per sample "
            "or qa_category_counts_by_sample at top level."
        )
        return

    categories = sorted(
        {cat for row in rows_with_cats for cat in row["qa_category_counts"].keys()},
        key=natural_key,
    )
    labels = [row["sample_id"] for row in rows_with_cats]
    bottoms = [0.0] * len(rows_with_cats)
    colors = plt.cm.Set2.colors

    fig, ax = plt.subplots(figsize=(12, 6))
    for idx, cat in enumerate(categories):
        values = [safe_number(row["qa_category_counts"].get(cat)) for row in rows_with_cats]
        ax.bar(labels, values, bottom=bottoms, label=cat, color=colors[idx % len(colors)])
        bottoms = [base + value for base, value in zip(bottoms, values)]

    style_axes(ax, "So cau hoi chia theo danh muc trong tung cuoc hoi thoai", "QA count")
    ax.tick_params(axis="x", rotation=35)
    ax.legend(title="Category", bbox_to_anchor=(1.02, 1), loc="upper left")
    save_current(outdir, "04_qa_category_by_conversation.png")


def plot_session_heatmap(report: dict[str, Any], outdir: Path) -> None:
    detailed = report.get("detailed_sessions")
    if not isinstance(detailed, list) or not detailed:
        print("Skipped session heatmap: detailed_sessions missing.")
        return

    sample_ids = []
    session_ids = set()
    lookup: dict[tuple[str, str], float] = {}

    for idx, item in enumerate(detailed, start=1):
        if not isinstance(item, dict):
            continue
        sample_id = str(item.get("sample_id") or f"sample_{idx}")
        sample_ids.append(sample_id)
        for session in item.get("sessions", []):
            if not isinstance(session, dict):
                continue
            session_id = str(session.get("session_id") or "unknown")
            session_ids.add(session_id)
            lookup[(sample_id, session_id)] = safe_number(session.get("turn_count"))

    sample_ids = sorted(sample_ids, key=natural_key)
    session_list = sorted(session_ids, key=natural_key)
    matrix = [
        [lookup.get((sample_id, session_id), math.nan) for sample_id in sample_ids]
        for session_id in session_list
    ]

    fig_height = max(6, min(16, 0.35 * len(session_list)))
    fig, ax = plt.subplots(figsize=(12, fig_height))
    image = ax.imshow(matrix, aspect="auto", cmap="YlGnBu")
    ax.set_title("Mat do turn_count theo session va cuoc hoi thoai", fontsize=12, fontweight="bold", pad=10)
    ax.set_xticks(range(len(sample_ids)))
    ax.set_xticklabels(sample_ids, rotation=35, ha="right")
    ax.set_yticks(range(len(session_list)))
    ax.set_yticklabels(session_list)
    fig.colorbar(image, ax=ax, label="Turn count")
    save_current(outdir, "05_session_turn_heatmap.png")


def plot_stats_summary(report: dict[str, Any], outdir: Path) -> None:
    metrics = [
        ("Turns/sample", "turns_per_sample"),
        ("QAs/sample", "qas_per_sample"),
        ("Sessions/sample", "sessions_per_sample"),
        ("Words/turn", "words_per_turn"),
        ("Chars/turn", "chars_per_turn"),
    ]
    fields = ["min", "mean", "median", "max"]
    available = [(label, key) for label, key in metrics if isinstance(report.get(key), dict)]
    if not available:
        print("Skipped stats summary: no aggregate stat blocks found.")
        return

    x = range(len(available))
    width = 0.18
    fig, ax = plt.subplots(figsize=(12, 5.5))
    colors = ["#4d9de0", "#52a568", "#d88c2d", "#c65f5f"]

    for idx, field in enumerate(fields):
        values = [get_stat(report, key, field) for _, key in available]
        offsets = [pos + (idx - 1.5) * width for pos in x]
        ax.bar(offsets, values, width=width, label=field, color=colors[idx])

    ax.set_xticks(list(x))
    ax.set_xticklabels([label for label, _ in available], rotation=15, ha="right")
    style_axes(ax, "Tom tat phan bo cac chi so chinh", "Value")
    ax.legend()
    save_current(outdir, "06_distribution_summary.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default=JSON_PATH, help="Path to LOCOMO stats JSON")
    parser.add_argument("--outdir", default=DEFAULT_OUTDIR, help="Directory for output PNG files")
    args = parser.parse_args()

    if not args.json:
        raise SystemExit("Please set JSON_PATH in the script or pass --json path/to/file.json")

    report = load_report(args.json)
    outdir = Path(args.outdir)
    rows = extract_conversation_rows(report)

    plot_overview(report, rows, outdir)
    plot_conversation_volume(rows, outdir)
    plot_qa_global(report, outdir)
    plot_qa_by_conversation(rows, outdir)
    plot_session_heatmap(report, outdir)
    plot_stats_summary(report, outdir)


if __name__ == "__main__":
    main()
