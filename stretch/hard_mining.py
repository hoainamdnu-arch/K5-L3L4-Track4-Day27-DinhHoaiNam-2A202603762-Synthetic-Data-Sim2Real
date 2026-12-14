"""ST2: python -m stretch.hard_mining; so sánh hai cách chọn 50% kho sạch."""
from __future__ import annotations

import numpy as np

from lib.io import write_json
from lib.model import train_detector_head
from stretch.common import OUTPUT, curated_pool, evaluate_pool, load_data, plot_comparison


def main():
    pack = load_data()
    R = pack.real
    hv = R["honest_val_mask"].astype(bool)
    model = train_detector_head(R["emb"][~hv], R["label"][~hv])
    X, y, stats = curated_pool(pack)
    probs = model.predict_proba(X)
    k = len(y) // 2
    # lexsort phá hoà theo chỉ số, giữ phép chọn hard-mining tất định.
    hard = np.lexsort((np.arange(len(y)), np.abs(probs - 0.5)))[:k]
    random = np.sort(np.random.default_rng(42).choice(len(y), size=k, replace=False))
    experiments = {
        "all_clean": evaluate_pool(pack, X, y),
        "random_half": evaluate_pool(pack, X[random], y[random]),
        "hard_half": evaluate_pool(pack, X[hard], y[hard]),
    }
    write_json(OUTPUT / "st2_hard_mining.json", {
        "mshv": pack.meta["mshv"], "seed": 42, "pool_stats": stats,
        "pool_samples": len(y), "half_samples": k,
        "random_indices": random, "hard_indices": hard,
        "random_mean_margin": float(np.mean(np.abs(probs[random] - 0.5))),
        "hard_mean_margin": float(np.mean(np.abs(probs[hard] - 0.5))),
        "experiments": experiments,
    })
    plot_comparison(experiments, OUTPUT / "st2_hard_mining.png")
    print("ST2: pool =", len(y), "; mỗi tập con =", k)
    for name, row in experiments.items():
        print(name, "alpha =", row["selection"]["selected_alpha"],
              "NR recall =", row["calibrated_per_slice"]["night_rain"]["recall"],
              "DC F1 =", row["calibrated_per_slice"]["day_clear"]["f1"])


if __name__ == "__main__":
    main()
