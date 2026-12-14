"""ST1: python -m stretch.tune_trust; chọn ngưỡng chỉ từ 60 mẫu kiểm tay."""
from __future__ import annotations

import numpy as np

from lib.io import write_json
from starter import label_trust
from stretch.common import OUTPUT, curated_pool, evaluate_pool, load_data, plot_comparison


def main():
    pack = load_data()
    G = pack.gen
    rows = []
    for min_iou in np.round(np.linspace(0.40, 0.80, 9), 2):
        for min_score in np.round(np.linspace(0.35, 0.80, 10), 2):
            keep, stats = label_trust.filter_label_trust(G, float(min_iou), float(min_score))
            quality = label_trust.audit_filter_quality(keep, G["audit_mask"], G["audit_is_clean"])
            rows.append({"min_iou": float(min_iou), "min_score": float(min_score),
                         "kept_total": stats["kept"], **quality})
    eligible = [r for r in rows if r["clean_precision_kept"] >= 0.98 and r["kept_in_audit"] > 0]
    if not eligible:
        raise RuntimeError("Không có cặp ngưỡng đạt precision >= 0.98 trên tập kiểm tay")
    # Hoà số mẫu audit thì ưu tiên cổng chặt hơn; không dùng nhãn validation để chọn ngưỡng.
    chosen = max(eligible, key=lambda r: (r["kept_in_audit"], r["min_iou"], r["min_score"]))
    experiments, pool_stats = {}, {}
    for name, iou, score in (("fixed", 0.60, 0.55),
                             ("audit_tuned", chosen["min_iou"], chosen["min_score"])):
        X, y, stats = curated_pool(pack, iou, score)
        experiments[name] = evaluate_pool(pack, X, y)
        pool_stats[name] = stats
    result = {"mshv": pack.meta["mshv"], "audit_samples": int(np.sum(G["audit_mask"])),
              "selection_rule": "precision >= .98; max kept_in_audit; ties: higher IoU, higher score",
              "chosen_thresholds": chosen, "grid": rows,
              "pool_stats": pool_stats, "experiments": experiments}
    write_json(OUTPUT / "st1_trust.json", result)
    plot_comparison(experiments, OUTPUT / "st1_trust.png")
    print("ST1:", chosen)
    for name, row in experiments.items():
        print(name, "alpha =", row["selection"]["selected_alpha"],
              "NR recall =", row["calibrated_per_slice"]["night_rain"]["recall"],
              "DC F1 =", row["calibrated_per_slice"]["day_clear"]["f1"])


if __name__ == "__main__":
    main()
