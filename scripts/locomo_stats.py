#!/usr/bin/env python3
"""
Compute statistics for LOCOMO dataset.
Prints summary and optionally saves JSON report.

Usage:
    python scripts/locomo_stats.py --data data/locomo10.json --output results/locomo_stats.json
"""
import argparse
import json
import statistics
from pathlib import Path
import sys

# Make project importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.locomo_loader import LocomoLoader


def summarize(samples):
    total_samples = len(samples)
    turns_per_sample = [len(s.conversations) for s in samples]
    total_turns = sum(turns_per_sample)

    qa_counts = [len(s.qa_pairs) for s in samples]
    total_qas = sum(qa_counts)

    # QA category distribution
    cat_counts = {}
    for s in samples:
        for qa in s.qa_pairs:
            cat_counts[qa.category] = cat_counts.get(qa.category, 0) + 1

    # Sessions per sample (based on session_id in turns)
    sessions_per_sample = []
    for s in samples:
        session_ids = set()
        for t in s.conversations:
            if t.session_id is not None:
                session_ids.add(t.session_id)
        # if no session_id present, treat as 1 session
        sessions_per_sample.append(len(session_ids) if session_ids else 1)

    # Words/chars per turn
    words_per_turn = []
    chars_per_turn = []
    for s in samples:
        for t in s.conversations:
            text = (t.text or "").strip()
            words_per_turn.append(len(text.split()))
            chars_per_turn.append(len(text))

    def stats(arr):
        if not arr:
            return {"count": 0}
        return {
            "count": len(arr),
            "min": min(arr),
            "max": max(arr),
            "mean": statistics.mean(arr),
            "median": statistics.median(arr),
            "stdev": statistics.pstdev(arr) if len(arr) > 1 else 0.0,
        }

    report = {
        "total_samples": total_samples,
        "total_turns": total_turns,
        "turns_per_sample": stats(turns_per_sample),
        "total_qas": total_qas,
        "qas_per_sample": stats(qa_counts),
        "qa_category_counts": cat_counts,
        "sessions_per_sample": stats(sessions_per_sample),
        "words_per_turn": stats(words_per_turn),
        "chars_per_turn": stats(chars_per_turn),
    }

    # Detailed per-sample, per-session breakdown
    detailed = []
    for s in samples:
        sample_entry = {"sample_id": getattr(s, 'sample_id', None), "sessions": []}
        # Group turns by session_id (fall back to index groups when None)
        by_session = {}
        auto_idx = 0
        for t in s.conversations:
            sid = t.session_id if t.session_id is not None else f"auto_{auto_idx}"
            # if auto grouping, increment after first use
            if sid.startswith('auto_') and sid not in by_session:
                auto_idx += 1
            by_session.setdefault(sid, []).append(t)

        for sid, turns in by_session.items():
            texts = [ (t.text or '').strip() for t in turns ]
            words = sum(len(txt.split()) for txt in texts)
            chars = sum(len(txt) for txt in texts)
            sample_entry['sessions'].append({
                'session_id': sid,
                'turn_count': len(turns),
                'words': words,
                'chars': chars,
            })

        detailed.append(sample_entry)

    report['detailed_sessions'] = detailed

    return report


def print_report(report):
    print("=== LOCOMO DATASET STATISTICS ===")
    print(f"Total samples: {report['total_samples']}")
    print(f"Total turns: {report['total_turns']}")
    tp = report['turns_per_sample']
    print(f"Turns per sample — count={tp['count']}, mean={tp.get('mean',0):.2f}, median={tp.get('median',0)} , min={tp.get('min',0)}, max={tp.get('max',0)}")
    print(f"Total QA pairs: {report['total_qas']}")
    qp = report['qas_per_sample']
    print(f"QA per sample — count={qp['count']}, mean={qp.get('mean',0):.2f}, median={qp.get('median',0)}, min={qp.get('min',0)}, max={qp.get('max',0)}")
    print("QA category counts:")
    for k, v in report['qa_category_counts'].items():
        print(f"  {k}: {v}")
    sp = report['sessions_per_sample']
    print(f"Sessions per sample — mean={sp.get('mean',0):.2f}, median={sp.get('median',0)}")
    wp = report['words_per_turn']
    print(f"Words per turn — mean={wp.get('mean',0):.2f}, median={wp.get('median',0)}, min={wp.get('min',0)}, max={wp.get('max',0)}")
    cp = report['chars_per_turn']
    print(f"Chars per turn — mean={cp.get('mean',0):.1f}, median={cp.get('median',0)}, min={cp.get('min',0)}, max={cp.get('max',0)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, help='Path to LOCOMO JSON file')
    parser.add_argument('--output', help='Optional path to save JSON report')
    args = parser.parse_args()

    loader = LocomoLoader(args.data)
    samples = loader.load()

    report = summarize(samples)
    print_report(report)

    if args.output:
        outp = Path(args.output)
        outp.parent.mkdir(parents=True, exist_ok=True)
        with open(outp, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"Saved report to {outp}")


if __name__ == '__main__':
    main()
