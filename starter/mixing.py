"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    errs = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if int(np.sum(m)) > 0:
            errs.append(float(np.sum(m)) / n * abs(float(np.mean(y[m])) - float(np.mean(p[m]))))
    return float(np.sum(errs))


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    if not 0.0 <= alpha <= 0.95:
        raise ValueError("alpha phải nằm trong [0.0, 0.95]")
    real_X, real_y = np.asarray(real_X), np.asarray(real_y)
    synth_X, synth_y = np.asarray(synth_X), np.asarray(synth_y)
    budget = len(real_y)
    if alpha <= 0.0 or not len(synth_y):
        return real_X.copy(), real_y.copy(), np.ones(budget, dtype=float)
    return (
        np.vstack([real_X, synth_X]),
        np.concatenate([real_y, synth_y]),
        np.concatenate([np.full(budget, 1.0 - alpha),
                        np.full(len(synth_y), alpha * budget / len(synth_y))]),
    )


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    if not sweep_rows:
        raise ValueError("sweep_rows không được rỗng")
    baseline = min(sweep_rows, key=lambda row: row["alpha"])
    base_guard = baseline.get("day_clear_f1", baseline["day_clear_recall"])
    min_guard = base_guard - max_day_drop
    min_recall = baseline["day_clear_recall"] - max_day_drop
    eligible, rejected = [], []
    for row in sweep_rows:
        guard = row.get("day_clear_f1", row["day_clear_recall"])
        if guard + 1e-12 >= min_guard and row["day_clear_recall"] + 1e-12 >= min_recall:
            eligible.append(row)
        else:
            rejected.append(row)
    best_recall = max(row["night_rain_recall"] for row in eligible)
    chosen = min((row for row in eligible if best_recall - row["night_rain_recall"] <= 1e-9),
                 key=lambda row: row["alpha"])
    return {
        "selected_alpha": float(chosen["alpha"]),
        "baseline_day_clear_f1": float(base_guard),
        "min_allowed_day_clear_f1": float(min_guard),
        "selected_night_rain_recall": float(chosen["night_rain_recall"]),
        "selected_day_clear_f1": float(chosen.get("day_clear_f1", chosen["day_clear_recall"])),
        "selected_day_clear_recall": float(chosen["day_clear_recall"]),
        "eligible_alphas": [float(row["alpha"]) for row in eligible],
        "rejected_alphas": [float(row["alpha"]) for row in rejected],
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    y = np.asarray(y_true).ravel()
    p = np.asarray(y_prob, dtype=float).ravel()
    slices = np.asarray(slice_ids).ravel()
    day_neg = (slices == 0) & (y == 0)
    night_pos, night_neg = (slices == 3) & (y == 1), (slices == 3) & (y == 0)
    rows = []
    for threshold in np.round(np.linspace(0.15, 0.85, 15), 2):
        pred = p >= threshold
        tp = int(np.count_nonzero(pred & night_pos))
        fp = int(np.count_nonzero(pred & night_neg))
        fn = int(np.count_nonzero(~pred & night_pos))
        rows.append({
            "threshold": float(threshold),
            "night_rain_f1": 2.0 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "night_rain_recall": tp / (tp + fn) if tp + fn else 0.0,
            "day_clear_fpr": float(np.count_nonzero(pred & day_neg) / np.count_nonzero(day_neg))
            if np.any(day_neg) else 0.0,
        })
    feasible = [row for row in rows if row["day_clear_fpr"] <= max_day_fpr]
    if not feasible:
        min_fpr = min(row["day_clear_fpr"] for row in rows)
        feasible = [row for row in rows if row["day_clear_fpr"] == min_fpr]
    best_f1 = max(row["night_rain_f1"] for row in feasible)
    tied = [row for row in feasible if best_f1 - row["night_rain_f1"] <= 1e-9]
    return min(tied, key=lambda row: (round(abs(row["threshold"] - 0.5), 12), row["threshold"]))


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    from lib.model import DetectorHead, train_detector_head
    from starter import audit, curation, label_trust, sim_adapt

    # Chỉ dùng nhãn real_val để chọn cấu hình; không nhập dữ liệu test ẩn.
    X_tr = np.asarray(real_train_X, dtype=float)
    y_tr = np.asarray(real_train_y).ravel()
    X_va = np.asarray(real_val_X, dtype=float)
    y_va = np.asarray(real_val_y).ravel()
    slices = np.asarray(real_val_slices).ravel()
    baseline = train_detector_head(X_tr, y_tr)
    if not len(y_va):
        return {"w": baseline.w.copy(), "b": baseline.b, "threshold": 0.5}

    base_metrics = audit.slice_metrics(y_va, baseline.predict_proba(X_va), slices)
    base_day = base_metrics["per_slice"]["day_clear"]
    day_neg = (slices == 0) & (y_va == 0)
    base_fpr = float(np.mean(baseline.predict_proba(X_va[day_neg]) >= 0.5)) if np.any(day_neg) else 0.0
    max_fpr = max(0.05, base_fpr)

    trusted, _ = label_trust.filter_label_trust(gen_pack)
    kept, _ = curation.dedup_and_decontaminate(gen_pack["emb"], trusted, X_va)
    gen_X, gen_y = gen_pack["emb"][kept], gen_pack["label"][kept]
    sim_X, sim_y, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels)
    sources = []
    if len(gen_y):
        sources.append((gen_X, gen_y))
    if len(sim_y) and len(real_unlabeled_nr):
        gap = sim_adapt.estimate_real_gap(sim_X, real_unlabeled_nr)
        # Ba lần DR tất định giảm phụ thuộc vào một mặt nạ dropout ngẫu nhiên.
        sim_X = np.vstack([sim_adapt.apply_targeted_dr(sim_X, gap, seed=seed)
                           for seed in (12, 42, 73)])
        sim_y = np.tile(sim_y, 3)
        sources.append((sim_X, sim_y))

    best = {"w": baseline.w.copy(), "b": baseline.b, "threshold": 0.5}
    best_quality = -np.inf
    best_alpha = np.inf

    def consider(head, alpha):
        nonlocal best, best_quality, best_alpha
        # Platt scaling đơn điệu: fit hai tham số trên logits của validation.
        # Thử cả xác suất gốc để tránh ép một hiệu chuẩn không có ích.
        variants = [head]
        if len(np.unique(y_va)) == 2:
            logits = X_va @ head.w + head.b
            calibrator = train_detector_head(logits[:, None], y_va, l2_reg=3.5)
            slope = float(calibrator.w[0])
            if 0.25 <= slope <= 4.0:
                variants.append(DetectorHead(head.w * slope, head.b * slope + calibrator.b))
        for variant in variants:
            probs = variant.predict_proba(X_va)
            ece = expected_calibration_error(y_va, probs)
            for threshold in np.round(np.linspace(0.15, 0.85, 15), 2):
                metrics = audit.slice_metrics(y_va, probs, slices, float(threshold))
                day = metrics["per_slice"]["day_clear"]
                fpr = float(np.mean(probs[day_neg] >= threshold)) if np.any(day_neg) else 0.0
                if (day["f1"] + 1e-12 < base_day["f1"] - 0.025
                        or day["recall"] + 1e-12 < base_day["recall"] - 0.025
                        or fpr > max_fpr + 1e-12):
                    continue
                # F1 của ca hiếm là mục tiêu, ECE là hình phạt mềm.
                quality = metrics["per_slice"]["night_rain"]["f1"] - 0.5 * ece
                if (quality > best_quality + 1e-9
                        or (abs(quality - best_quality) <= 1e-9 and alpha < best_alpha)):
                    best_quality, best_alpha = quality, alpha
                    best = {"w": variant.w.copy(), "b": float(variant.b),
                            "threshold": float(threshold)}

    consider(baseline, 0.0)
    if sources:
        # Cân bằng tổng trọng số giữa các nguồn và hai lớp trong mỗi nguồn.
        # Không nhân số lần cập nhật khi tăng lượng dữ liệu tổng hợp.
        pools = [sources]
        if len(sources) > 1:
            pools.extend([[source] for source in sources])
        for pool in pools:
            synth_X = np.vstack([X for X, _ in pool])
            synth_y = np.concatenate([y for _, y in pool])
            source_weights = []
            for _, labels in pool:
                classes, counts = np.unique(labels, return_counts=True)
                weights = np.zeros(len(labels), dtype=float)
                for label, count in zip(classes, counts):
                    weights[labels == label] = 1.0 / (len(pool) * len(classes) * count)
                source_weights.append(weights)
            synth_weights = np.concatenate(source_weights)
            for alpha in (0.10, 0.20, 0.30, 0.45, 0.60):
                X_mix, y_mix, weights = make_same_budget_mix(X_tr, y_tr, synth_X, synth_y, alpha)
                weights[len(y_tr):] = synth_weights * (alpha * len(y_tr))
                consider(train_detector_head(X_mix, y_mix, weights), alpha)
    return best
