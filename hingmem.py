"""
HingMem Evaluation on LoCoMo Dataset
=====================================
Pipeline:
  1. Load LoCoMo conversation (1 conversation demo)
  2. Merge all sessions → flat turn list (với ground-truth labels)
  3. Run HingMem để phát hiện topic boundaries → predicted sessions
  4. Evaluate: predicted vs ground-truth (Pk, WindowDiff, ARI, NMI, Boundary F1)
  5. Threshold sweep để tìm ngưỡng tối ưu

HingMem (TF-IDF variant — dùng khi offline, không cần sentence-transformers):
  - Encode mỗi turn bằng TF-IDF bigrams
  - Sliding window cosine similarity giữa cửa sổ trái vs phải
  - Valley dưới threshold → topic boundary → new session
"""

import numpy as np
from collections import defaultdict
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from typing import List, Dict, Tuple

# ═══════════════════════════════════════════════════════════════
# 1. MOCK LOCOMO DATA  (cấu trúc JSON thực của dataset)
# ═══════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════
# 1. LOAD LOCOMO DATA
# ═══════════════════════════════════════════════════════════════

def load_mock_conversation():
    """
    Sinh một đoạn hội thoại dài gồm nhiều topic.
    Mỗi topic đóng vai trò như một session (ground truth).
    """

    conversation = {
        "speaker_a": "Alice",
        "speaker_b": "Bob",

        # ================= Topic 1: Du lịch Đà Lạt =================
        "session_1": [
            {"speaker": "Alice", "text": "Chào Bob, cuối tuần vừa rồi cậu làm gì?"},
            {"speaker": "Bob", "text": "Mình đi Đà Lạt ba ngày với gia đình."},
            {"speaker": "Alice", "text": "Đà Lạt mùa này lạnh không?"},
            {"speaker": "Bob", "text": "Buổi tối khoảng 16 độ, khá dễ chịu."},
            {"speaker": "Alice", "text": "Cậu đi bằng máy bay hay xe khách?"},
            {"speaker": "Bob", "text": "Mình bay từ Hà Nội vào rồi thuê xe."},
            {"speaker": "Alice", "text": "Ở khách sạn hay homestay?"},
            {"speaker": "Bob", "text": "Ở homestay gần Hồ Xuân Hương."},
            {"speaker": "Alice", "text": "Có ghé quán cà phê nào đẹp không?"},
            {"speaker": "Bob", "text": "Có, mình đến Túi Mơ To và Horizon Coffee."},
            {"speaker": "Alice", "text": "View ở Horizon có đẹp như trên mạng không?"},
            {"speaker": "Bob", "text": "Đẹp hơn mình tưởng, đặc biệt lúc bình minh."},
            {"speaker": "Alice", "text": "Có đi săn mây không?"},
            {"speaker": "Bob", "text": "Có, dậy từ 4 giờ sáng để lên đồi."},
            {"speaker": "Alice", "text": "Ăn gì ngon nhất?"},
            {"speaker": "Bob", "text": "Lẩu gà lá é và bánh căn."},
            {"speaker": "Alice", "text": "Nghe hấp dẫn quá."},
            {"speaker": "Bob", "text": "Lần sau đi cùng nhé."},
        ],

        # ================= Topic 2: Machine Learning =================
        "session_2": [
            {"speaker": "Alice", "text": "À mà tuần sau cậu thi môn Machine Learning đúng không?"},
            {"speaker": "Bob", "text": "Ừ, mình đang ôn phần Neural Network."},
            {"speaker": "Alice", "text": "Transformer có khó không?"},
            {"speaker": "Bob", "text": "Khá khó, đặc biệt là attention."},
            {"speaker": "Alice", "text": "Mình đang đọc paper BERT."},
            {"speaker": "Bob", "text": "Mình thì học qua PyTorch."},
            {"speaker": "Alice", "text": "Có học CNN nữa không?"},
            {"speaker": "Bob", "text": "Có, phần nhận dạng ảnh."},
            {"speaker": "Alice", "text": "Còn RNN?"},
            {"speaker": "Bob", "text": "Chủ yếu để xử lý chuỗi."},
            {"speaker": "Alice", "text": "Thầy có hỏi backpropagation không?"},
            {"speaker": "Bob", "text": "Có, gần như chắc chắn."},
            {"speaker": "Alice", "text": "Optimizer cậu dùng gì?"},
            {"speaker": "Bob", "text": "Adam là chủ yếu."},
            {"speaker": "Alice", "text": "Có thử SGD chưa?"},
            {"speaker": "Bob", "text": "Có nhưng hội tụ chậm hơn."},
            {"speaker": "Alice", "text": "Chúc cậu thi tốt."},
            {"speaker": "Bob", "text": "Cảm ơn nhé."},
        ],

        # ================= Topic 3: Ăn uống =================
        "session_3": [
            {"speaker": "Alice", "text": "Trưa nay ăn gì chưa?"},
            {"speaker": "Bob", "text": "Mình vừa ăn bún bò."},
            {"speaker": "Alice", "text": "Quán đó ngon không?"},
            {"speaker": "Bob", "text": "Khá ngon, nước dùng đậm vị."},
            {"speaker": "Alice", "text": "Có đông khách không?"},
            {"speaker": "Bob", "text": "Lúc mình đến thì gần kín bàn."},
            {"speaker": "Alice", "text": "Giá bao nhiêu?"},
            {"speaker": "Bob", "text": "Khoảng 55 nghìn một tô."},
            {"speaker": "Alice", "text": "Có gọi thêm nước không?"},
            {"speaker": "Bob", "text": "Có, một ly trà đá."},
            {"speaker": "Alice", "text": "Mai thử ăn lẩu nhé."},
            {"speaker": "Bob", "text": "Được, mình thích lẩu Thái."},
            {"speaker": "Alice", "text": "Hay ăn buffet?"},
            {"speaker": "Bob", "text": "Buffet cũng được."},
            {"speaker": "Alice", "text": "Khoảng 7 giờ nhé."},
            {"speaker": "Bob", "text": "Ok, mình sẽ đặt bàn."},
        ],

        # ================= Topic 4: Bóng đá =================
        "session_4": [
            {"speaker": "Bob", "text": "Cậu có xem trận bóng tối qua không?"},
            {"speaker": "Alice", "text": "Có, trận rất kịch tính."},
            {"speaker": "Bob", "text": "Đội mình ghi bàn phút cuối."},
            {"speaker": "Alice", "text": "Thủ môn cũng bắt rất hay."},
            {"speaker": "Bob", "text": "Tiền đạo bỏ lỡ khá nhiều cơ hội."},
            {"speaker": "Alice", "text": "Nhưng bàn thắng cuối rất đẹp."},
            {"speaker": "Bob", "text": "HLV thay người hợp lý."},
            {"speaker": "Alice", "text": "Chiến thuật hiệp hai hiệu quả hơn."},
            {"speaker": "Bob", "text": "Hy vọng mùa này vô địch."},
            {"speaker": "Alice", "text": "Đối thủ cạnh tranh vẫn rất mạnh."},
            {"speaker": "Bob", "text": "Nếu giữ phong độ thì có cơ hội."},
            {"speaker": "Alice", "text": "Mình sẽ xem trận tuần sau."},
            {"speaker": "Bob", "text": "Mình cũng vậy."},
        ],

        # ================= Topic 5: Đọc sách =================
        "session_5": [
            {"speaker": "Alice", "text": "Dạo này cậu có đọc sách gì không?"},
            {"speaker": "Bob", "text": "Mình đang đọc Atomic Habits."},
            {"speaker": "Alice", "text": "Cuốn đó nói nhiều về thói quen."},
            {"speaker": "Bob", "text": "Đúng rồi."},
            {"speaker": "Alice", "text": "Điều gì cậu thích nhất?"},
            {"speaker": "Bob", "text": "Khái niệm cải thiện 1% mỗi ngày."},
            {"speaker": "Alice", "text": "Nghe khá thực tế."},
            {"speaker": "Bob", "text": "Mình đang áp dụng để học."},
            {"speaker": "Alice", "text": "Mình thì đọc Clean Code."},
            {"speaker": "Bob", "text": "Cuốn đó rất hay."},
            {"speaker": "Alice", "text": "Đặc biệt là phần đặt tên biến."},
            {"speaker": "Bob", "text": "Và cách refactor."},
            {"speaker": "Alice", "text": "Sau đó mình muốn đọc Design Patterns."},
            {"speaker": "Bob", "text": "Mình cũng định mua."},
            {"speaker": "Alice", "text": "Có thể trao đổi sách."},
            {"speaker": "Bob", "text": "Ý hay đấy."},
        ],

        # ================= Topic 6: Laptop =================
        "session_6": [
            {"speaker": "Bob", "text": "Cuối tháng này định mua laptop mới."},
            {"speaker": "Alice", "text": "Định mua MacBook hay Windows?"},
            {"speaker": "Bob", "text": "Chắc MacBook Air M4."},
            {"speaker": "Alice", "text": "Nếu lập trình AI thì RAM nên từ 24GB."},
            {"speaker": "Bob", "text": "Ừ, mình cũng đang cân nhắc."},
            {"speaker": "Alice", "text": "SSD bao nhiêu là đủ?"},
            {"speaker": "Bob", "text": "Mình nghĩ 1TB."},
            {"speaker": "Alice", "text": "Có dùng GPU ngoài không?"},
            {"speaker": "Bob", "text": "Không, chủ yếu train nhỏ."},
            {"speaker": "Alice", "text": "Nếu train lớn thì dùng cloud."},
            {"speaker": "Bob", "text": "Đúng rồi."},
            {"speaker": "Alice", "text": "Có xem Dell XPS chưa?"},
            {"speaker": "Bob", "text": "Có nhưng pin không bằng MacBook."},
            {"speaker": "Alice", "text": "Bao giờ mua?"},
            {"speaker": "Bob", "text": "Có lẽ cuối tháng khi có khuyến mãi."},
            {"speaker": "Alice", "text": "Nhớ báo mình review nhé."},
            {"speaker": "Bob", "text": "Chắc chắn rồi."},
        ],
    }

    return [{"conversation": conversation}]
# ═══════════════════════════════════════════════════════════════
# 2. FLATTEN
# ═══════════════════════════════════════════════════════════════

from typing import Dict, List, Tuple


def flatten_sessions(item: Dict) -> Tuple[List[Dict], List[int]]:
    """
    Flatten LoCoMo conversation.

    Input:
        item = một phần tử của locomo10.json

    Output:
        flat_turns
        labels
    """

    conv = item["conversation"]

    flat_turns = []
    labels = []

    gid = 0
    session_id = 1

    while True:

        session_key = f"session_{session_id}"

        if session_key not in conv:
            break

        turns = conv[session_key]

        for turn in turns:

            flat_turns.append(
                {
                    "global_turn_id": gid,
                    "session_id": session_id,
                    "speaker": turn["speaker"],
                    "text": turn["text"],
                }
            )

            labels.append(session_id)
            gid += 1

        session_id += 1

    return flat_turns, labels


# ═══════════════════════════════════════════════════════════════
# 3. HINGMEM
# ═══════════════════════════════════════════════════════════════

class HingMem:
    """
    Topic boundary detector dùng SentenceTransformer embedding.
    """

    _embedder = SentenceTransformer("multi-qa-mpnet-base-dot-v1")

    def __init__(
        self,
        window_size: int = 2,
        threshold: float = 0.30,
        min_seg_len: int = 3,
        smooth_k: int = 3,
    ):
        self.window_size = window_size
        self.threshold = threshold
        self.min_seg_len = min_seg_len
        self.smooth_k = smooth_k

    def _encode(self, texts):
        return self._embedder.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def _window_vec(self, emb, center, side):
        w = self.window_size
        n = len(emb)

        if side == "left":
            idxs = list(range(max(0, center - w), center))
        else:
            idxs = list(range(center, min(n, center + w)))

        if len(idxs) == 0:
            return np.zeros(emb.shape[1], dtype=np.float32)

        return emb[idxs].mean(axis=0)

    def _cosine(self, a, b):
        return float(np.dot(a, b))

    def detect_boundaries(self, texts):

        n = len(texts)

        emb = self._encode(texts)

        raw_sims = []

        for i in range(1, n):
            sim = self._cosine(
                self._window_vec(emb, i, "left"),
                self._window_vec(emb, i, "right"),
            )
            raw_sims.append((i, sim))

        arr = np.array([s for _, s in raw_sims])

        smoothed = np.convolve(
            arr,
            np.ones(self.smooth_k) / self.smooth_k,
            mode="same",
        )
        mu = smoothed.mean()
        sigma = smoothed.std()

        dynamic_threshold = mu - 0.8 * sigma

        boundaries = [0]

        for idx, (turn_idx, _) in enumerate(raw_sims):

            value = smoothed[idx]

            if idx == 0 or idx == len(smoothed)-1:
                continue

            left = smoothed[idx-1]
            right = smoothed[idx+1]

            is_local_minimum = (
                value < left and
                value < right
            )

            if (
                is_local_minimum
                and value < dynamic_threshold
                and turn_idx - boundaries[-1] >= self.min_seg_len
            ):
                boundaries.append(turn_idx)

        return boundaries, raw_sims, smoothed

    def assign_labels(self, n, boundaries):

        labels = []
        seg = 0
        bset = set(boundaries)

        for i in range(n):
            if i in bset and i > 0:
                seg += 1
            labels.append(seg)

        return labels


# ═══════════════════════════════════════════════════════════════
# 4. EVALUATION
# ═══════════════════════════════════════════════════════════════

def get_boundaries(labels):
    return {i for i in range(1, len(labels)) if labels[i] != labels[i - 1]}

def evaluate(ground_truth, predicted):
    n = len(ground_truth)
    true_b = get_boundaries(ground_truth)
    pred_b = get_boundaries(predicted)
    k = max(1, round(n / (len(true_b) + 1) / 2))

    def _err(metric):
        errs = 0
        for i in range(n - k):
            tc = len([b for b in true_b if i < b <= i + k])
            pc = len([b for b in pred_b if i < b <= i + k])
            if metric == "wd":
                errs += int(tc != pc)
            else:
                errs += int((ground_truth[i] == ground_truth[i+k]) !=
                             (predicted[i]    == predicted[i+k]))
        return errs / (n - k) if (n - k) > 0 else 0.0

    tp = len(true_b & pred_b)
    fp = len(pred_b - true_b)
    fn = len(true_b - pred_b)
    P  = tp / (tp + fp) if (tp + fp) else 0.0
    R  = tp / (tp + fn) if (tp + fn) else 0.0
    F1 = 2*P*R/(P+R) if (P+R) else 0.0

    return {
        "n_true": len(set(ground_truth)),
        "n_pred": len(set(predicted)),
        "true_boundaries": sorted(true_b),
        "pred_boundaries": sorted(pred_b),
        "precision": P, "recall": R, "f1": F1,
        "ari": adjusted_rand_score(ground_truth, predicted),
        "nmi": normalized_mutual_info_score(ground_truth, predicted),
        "pk":  _err("pk"),
        "wd":  _err("wd"),
        "k":   k,
    }


# ═══════════════════════════════════════════════════════════════
# 5. DISPLAY HELPERS
# ═══════════════════════════════════════════════════════════════

W = 65
def hdr(t):  print(f"\n{'═'*W}\n  {t}\n{'═'*W}")
def sec(t):  print(f"\n{'─'*50}\n  {t}\n{'─'*50}")
def bar(v, w=16): f=round(max(0,min(1,v))*w); return "█"*f+"░"*(w-f)

C = dict(reset="\033[0m", bold="\033[1m", green="\033[92m",
         red="\033[91m", yellow="\033[93m", dim="\033[2m")
def col(txt, *attrs): return "".join(C.get(a,"") for a in attrs)+str(txt)+C["reset"]


# ═══════════════════════════════════════════════════════════════
# 6. MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    hdr("HingMem × LoCoMo — Topic Segmentation Evaluation")

    # ── Step 1: Load ────────────────────────────────────────────
    sec("STEP 1 · Load LoCoMo Conversation")
    dataset = load_mock_conversation()

    conv = dataset[0]
    conversation = conv["conversation"]

    print("Conversation #0")
    print(
        f"Speakers : {conversation['speaker_a']} & {conversation['speaker_b']}"
    )
    conversation = conv["conversation"]

    session_id = 1
    while True:
        key = f"session_{session_id}"
        if key not in conversation:
            break
        date = conversation.get(f"session_{session_id}_date_time", "Unknown")
        print(
            f"[{session_id}] {date} ({len(conversation[key])} turns)"
        )
        session_id += 1

    # ── Step 2: Flatten ──────────────────────────────────────────
    sec("STEP 2 · Flatten Sessions → Single Turn List")
    flat_turns, gt_labels = flatten_sessions(conv)
    n = len(flat_turns)
    true_b = get_boundaries(gt_labels)
    print(f"  Total turns : {n}")
    print(f"  GT labels   : {gt_labels}")
    print(f"  GT boundary turns : {sorted(true_b)}  (← first turn of each new session)")

    print(f"\n  {'ID':>3}  {'GT':>4}  {'Spk':<6}  Text")
    print(f"  {'─'*3}  {'─'*4}  {'─'*6}  {'─'*52}")
    for t in flat_turns:
        i = t["global_turn_id"]
        is_bound = i in true_b
        prefix = col("▶ NEW SESSION  ", "green", "bold") if is_bound else "               "
        print(f"  {i:>3}  {'S'+str(t['session_id']):>4}  {t['speaker']:<6}  "
              f"{prefix}{t['text'][:48]}…")

    # ── Step 3: HingMem ─────────────────────────────────────────
    sec("STEP 3 · HingMem — Detect Topic Boundaries")
    texts = [t["text"] for t in flat_turns]
    hm    = HingMem(window_size=5, threshold=0.40, min_seg_len=3, smooth_k=3)
    boundaries, raw_sims, smoothed = hm.detect_boundaries(texts)
    pred_labels = hm.assign_labels(n, boundaries)

    print(f"\n  HyperParams: window={hm.window_size}  threshold={hm.threshold}  "
          f"min_seg={hm.min_seg_len}  smooth_k={hm.smooth_k}")
    print(f"\n  {'Turn':>5}  {'RawSim':>8}  {'Smoothed':>9}  Visualization          Decision")
    print(f"  {'─'*5}  {'─'*8}  {'─'*9}  {'─'*22}  {'─'*12}")
    for idx, (turn_idx, raw) in enumerate(raw_sims):
        sm = smoothed[idx]
        is_cut   = turn_idx in set(boundaries)
        is_true  = turn_idx in true_b
        decision = (col("✂ CUT (✓TP)", "green", "bold") if (is_cut and is_true) else
                    col("✂ CUT (✗FP)", "red",   "bold") if is_cut else
                    col("  miss (FN)", "red",   "dim")  if is_true else "")
        print(f"  {turn_idx:>5}  {raw:>8.4f}  {sm:>9.4f}  "
              f"[{bar(sm,20)}]  {decision}")

    print(f"\n  Detected boundaries : {boundaries}")
    print(f"  Predicted labels    : {pred_labels}")

    # ── Step 4: Turn-level Alignment ────────────────────────────
    sec("STEP 4 · Turn-level Alignment: GT vs Predicted")
    print(f"\n  {'ID':>4}  {'GT':>4}  {'Pred':>5}  {'OK':>4}  Text")
    print(f"  {'─'*4}  {'─'*4}  {'─'*5}  {'─'*4}  {'─'*50}")
    gt_0 = [g - 1 for g in gt_labels]   # 0-indexed để compare với pred
    n_correct = 0
    for i, t in enumerate(flat_turns):
        ok = (gt_0[i] == pred_labels[i])
        n_correct += ok
        mark = col("✓", "green") if ok else col("✗", "red")
        print(f"  {i:>4}  {'S'+str(gt_labels[i]):>4}  {'P'+str(pred_labels[i]):>5}"
              f"  {mark:>4}  {t['text'][:50]}…")
    print(f"\n  Turn-level accuracy: {n_correct}/{n} = {n_correct/n:.1%}")

    # ── Step 5: Metrics ─────────────────────────────────────────
    sec("STEP 5 · Quantitative Evaluation")
    m = evaluate(gt_0, pred_labels)
    print(f"\n  Sessions  GT={m['n_true']}  /  Predicted={m['n_pred']}")
    print(f"  True boundaries : {m['true_boundaries']}")
    print(f"  Pred boundaries : {m['pred_boundaries']}")

    rows = [
        ("Boundary Precision",          m["precision"], False),
        ("Boundary Recall",             m["recall"],    False),
        ("Boundary F1",                 m["f1"],        False),
        ("Adjusted Rand Index (ARI)",   m["ari"],       False),
        ("Normalized Mutual Info (NMI)",m["nmi"],       False),
        ("Pk            (↓ better)",    m["pk"],        True),
        ("WindowDiff    (↓ better)",    m["wd"],        True),
    ]
    print(f"\n  ┌{'─'*55}┐")
    print(f"  │  {'Metric':<36} {'Score':>8}  {'Visual':<8} │")
    print(f"  ├{'─'*55}┤")
    for name, val, low in rows:
        disp = 1-val if low else val
        good = val <= 0.3 if low else val >= 0.7
        mid  = val <= 0.5 if low else val >= 0.4
        c    = "green" if good else ("yellow" if mid else "red")
        print(f"  │  {name:<36} {col(f'{val:.4f}',c):>17}  {bar(disp,8):<8} │")
    print(f"  └{'─'*55}┘")
    print(f"  (Window k = {m['k']} turns)")

    # ── Step 6: Per-session breakdown ───────────────────────────
    sec("STEP 6 · Per-Session Breakdown")
    seg_map = defaultdict(lambda: {"turns": [], "pred": set()})
    for i, t in enumerate(flat_turns):
        seg_map[gt_labels[i]]["turns"].append(i)
        seg_map[gt_labels[i]]["pred"].add(pred_labels[i])

    for sid, d in sorted(seg_map.items()):
        turns, preds = d["turns"], d["pred"]
        pure  = len(preds) == 1
        status = col("PURE ✓", "green") if pure else col(f"SPLIT into {len(preds)} segments ✗", "red")
        print(f"\n  GT Session {sid}  Turns {turns[0]}–{turns[-1]}  ({len(turns)} turns)")
        print(f"    Pred segment IDs : {sorted(preds)}")
        print(f"    Status           : {status}")

    # ── Summary ─────────────────────────────────────────────────
    sec("SUMMARY")
    score = (m["f1"] + m["ari"]) / 2
    grade = ("Excellent 🎉" if score>=0.8 else "Good 👍" if score>=0.6
             else "Fair ⚠️" if score>=0.4 else "Poor ❌ (cần tăng threshold)")
    print(f"\n  Avg(F1, ARI) = {score:.4f}  →  {grade}")
    print(f"\n  Lưu ý: Score thấp khi dùng TF-IDF = bình thường (feature sparse).")
    print(f"  Với sentence-transformers, scores sẽ tăng đáng kể.")
    return flat_turns, gt_labels, gt_0


# ═══════════════════════════════════════════════════════════════
# 7. THRESHOLD SWEEP
# ═══════════════════════════════════════════════════════════════

def threshold_sweep(flat_turns, gt_labels):
    hdr("BONUS · Threshold Sweep — Tìm Ngưỡng Tối Ưu")
    texts = [t["text"] for t in flat_turns]
    gt_0  = [g - 1 for g in gt_labels]
    thresholds = [round(i/100, 2) for i in range(5, 60, 5)]

    results = []
    for thr in thresholds:
        hm = HingMem(window_size=2, threshold=thr, min_seg_len=2, smooth_k=3)
        b, _, _ = hm.detect_boundaries(texts)
        pred = hm.assign_labels(len(texts), b)
        m    = evaluate(gt_0, pred)
        results.append((thr, m))

    best_f1  = max(r[1]["f1"]  for r in results)
    best_ari = max(r[1]["ari"] for r in results)

    print(f"\n  {'Threshold':>10}  {'N_pred':>6}  "
          f"{'Boundary_F1':>12}  {'ARI':>8}  {'Pk':>8}  {'WD':>8}")
    print(f"  {'─'*10}  {'─'*6}  {'─'*12}  {'─'*8}  {'─'*8}  {'─'*8}")

    for thr, m in results:
        tag = ""
        if m["f1"]  == best_f1:  tag += col(" ★F1", "green", "bold")
        if m["ari"] == best_ari: tag += col(" ★ARI","yellow","bold")
        print(f"  {thr:>10.2f}  {m['n_pred']:>6}  {m['f1']:>12.4f}"
              f"  {m['ari']:>8.4f}  {m['pk']:>8.4f}  {m['wd']:>8.4f}{tag}")

    # Re-run with best F1 threshold
    best_thr, best_m = max(results, key=lambda x: x[1]["f1"])
    sec(f"Re-run với threshold tốt nhất = {best_thr}  (F1={best_m['f1']:.4f})")

    hm2  = HingMem(window_size=2, threshold=best_thr, min_seg_len=2, smooth_k=3)
    b2, _, _ = hm2.detect_boundaries(texts)
    pred2    = hm2.assign_labels(len(texts), b2)
    m2       = evaluate(gt_0, pred2)

    print(f"\n  GT  boundaries : {m2['true_boundaries']}")
    print(f"  Pred boundaries: {m2['pred_boundaries']}")
    print(f"\n  N sessions  GT={m2['n_true']}  Pred={m2['n_pred']}")
    print(f"  Boundary F1 : {m2['f1']:.4f}")
    print(f"  ARI         : {m2['ari']:.4f}")
    print(f"  Pk          : {m2['pk']:.4f}")
    print(f"  WindowDiff  : {m2['wd']:.4f}")

    seg_map = defaultdict(lambda: {"pred": set()})
    for i in range(len(flat_turns)):
        seg_map[gt_labels[i]]["pred"].add(pred2[i])
    print()
    for sid, d in sorted(seg_map.items()):
        pure   = len(d["pred"]) == 1
        status = col("PURE ✓", "green") if pure else col(f"SPLIT ✗ ({len(d['pred'])} segs)","red")
        print(f"  GT Session {sid}: pred segments {sorted(d['pred'])}  → {status}")


# ═══════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    flat_turns, gt_labels, gt_0 = main()
    threshold_sweep(flat_turns, gt_labels)