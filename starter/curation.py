"""CP3 · Khử mẫu gần trùng, chống rò rỉ tập kiểm định và tính cỡ mẫu hiệu dụng (ESS)."""
from __future__ import annotations

import numpy as np


def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Tính ma trận độ tương đồng cosine kích thước (N, M) giữa A (N, D) và B (M, D).

    An toàn với vector không (chia cho max(||v||_2, 1e-12)).
    Ví dụ: A = [[1, 0]], B = [[1, 1], [0, 2]] -> [[0.707107, 0.0]].
    """
    A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
    norm_a = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    norm_b = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    return norm_a @ norm_b.T


def dedup_and_decontaminate(
    embs: np.ndarray,
    candidate_mask: np.ndarray,
    val_embs: np.ndarray,
    dup_thresh: float = 0.95,
    leak_thresh: float = 0.95,
) -> tuple[np.ndarray, dict]:
    """Khử rò rỉ sang tập kiểm định thật (decontamination) và khử trùng lặp nội bộ (near-dedup).

    Quy tắc theo thứ tự trên các mẫu có `candidate_mask[i] == True`:
        1. Chống rò rỉ: nếu độ tương đồng cosine lớn nhất giữa mẫu i và `val_embs` >= `leak_thresh`
           (khi `len(val_embs) > 0`), loại mẫu i và tăng `dropped_val_leak`.
        2. Khử trùng lặp tham lam theo thứ tự chỉ số tăng dần: duyệt các ứng viên còn lại,
           giữ mẫu i nếu chưa có mẫu nào đã giữ trước đó có cosine similarity với i >= `dup_thresh`;
           ngược lại loại mẫu i và tăng `dropped_duplicate`.

    Trả về `(final_keep_mask, stats)` với `stats` gồm:
        `candidates_in`, `dropped_val_leak`, `dropped_duplicate`, `kept_final`.
    """
    candidates = np.flatnonzero(np.asarray(candidate_mask, dtype=bool))
    final_keep = np.zeros(len(embs), dtype=bool)
    stats = {"candidates_in": int(len(candidates)), "dropped_val_leak": 0,
             "dropped_duplicate": 0, "kept_final": 0}
    if len(val_embs) and len(candidates):
        leaked = np.max(cosine_sim_matrix(embs[candidates], val_embs), axis=1) >= leak_thresh
        stats["dropped_val_leak"] = int(np.count_nonzero(leaked))
        candidates = candidates[~leaked]
    similarities = cosine_sim_matrix(embs[candidates], embs[candidates])
    kept_positions = []
    for position, index in enumerate(candidates):
        if kept_positions and np.any(similarities[position, kept_positions] >= dup_thresh):
            stats["dropped_duplicate"] += 1
        else:
            final_keep[index] = True
            kept_positions.append(position)
    stats["kept_final"] = int(np.count_nonzero(final_keep))
    return final_keep, stats


def effective_sample_size(weights: np.ndarray) -> float:
    """Tính cỡ mẫu hiệu dụng Kish: ESS = (sum w_i)^2 / sum(w_i^2) cho trọng số không âm.

    Ví dụ (Slide 95): 980 mẫu trọng số 1 và 20 mẫu hiếm lặp lại ×10 (trọng số 10):
    tổng số lượt mẫu = 1180, nhưng sum(w^2) = 980 + 2000 = 2980 -> ESS = 1180^2 / 2980 ≈ 467.25.
    Trả về 0.0 nếu mảng rỗng hoặc tổng trọng số <= 0.
    """
    weights = np.asarray(weights, dtype=float).ravel()
    if not len(weights) or np.sum(weights) <= 0.0:
        return 0.0
    # ESS không đổi khi nhân mọi trọng số với cùng một hằng số.
    scaled = weights / np.max(weights)
    return float(np.sum(scaled) ** 2 / np.sum(scaled ** 2))


def select_informative_budget(
    labels: np.ndarray,
    v1_probs: np.ndarray,
    keep_mask: np.ndarray,
    budget_k: int = 120,
    min_class_ratio: float = 0.40,
) -> np.ndarray:
    """Chọn tối đa `budget_k` mẫu hữu ích nhất (bất định cao nhất) từ các mẫu đã qua lọc `keep_mask`,
    đồng thời bảo đảm cân bằng lớp (Active / Hard-Example Curation dưới ngân sách cố định).

    Độ bất định của mẫu i dưới model hiện tại `v1`: `u_i = 1.0 - |2 * p_i - 1.0|` (cao nhất bằng 1.0 khi p = 0.5).
    Quy tắc chọn tất định:
        1. Chỉ xét các chỉ số `i` có `keep_mask[i] == True`. Nếu tổng số ứng viên <= `budget_k`, giữ toàn bộ.
        2. Tách ứng viên thành 2 nhóm `pos` (`label == 1`) và `neg` (`label == 0`), mỗi nhóm sắp xếp theo
           `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        3. Định mức tối thiểu mỗi lớp: `q = int(math.floor(budget_k * min_class_ratio))`.
           Lấy trước tối đa `q` mẫu đầu từ `pos` và tối đa `q` mẫu đầu từ `neg`.
        4. Phần ngân sách còn dư (`budget_k - len(chosen)`) lấy tiếp từ các ứng viên chưa chọn của cả hai lớp
           theo `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        5. Trả về mảng bool `selected_mask` dài bằng `len(labels)`.
    """
    labels = np.asarray(labels).ravel()
    probs = np.asarray(v1_probs, dtype=float).ravel()
    selected = np.zeros(len(labels), dtype=bool)
    candidates = np.flatnonzero(keep_mask)
    if budget_k <= 0:
        return selected
    if len(candidates) <= budget_k:
        selected[candidates] = True
        return selected
    uncertainty = 1.0 - np.abs(2.0 * probs - 1.0)
    ordered = candidates[np.lexsort((candidates, -uncertainty[candidates]))]
    quota = int(np.floor(budget_k * min_class_ratio))
    for label in (1, 0):
        selected[ordered[labels[ordered] == label][:quota]] = True
    remaining = ordered[~selected[ordered]]
    selected[remaining[:budget_k - int(np.count_nonzero(selected))]] = True
    return selected
