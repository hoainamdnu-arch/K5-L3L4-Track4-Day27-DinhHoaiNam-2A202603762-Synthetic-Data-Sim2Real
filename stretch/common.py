"""Các phép đo dùng chung cho ST1 và ST2, không sửa pipeline đóng băng."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from lib.io import load_pack
from lib.model import train_detector_head
from starter import audit, curation, label_trust, mixing, sim_adapt

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "stretch" / "outputs"
ALPHAS = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85)


def load_data():
    return load_pack(ROOT / "data" / "my_data")


def curated_pool(pack, min_iou=0.60, min_score=0.55):
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    trusted, trust_stats = label_trust.filter_label_trust(G, min_iou, min_score)
    kept, dedup_stats = curation.dedup_and_decontaminate(G["emb"], trusted, R["emb"][hv])
    sim_X, sim_y, sim_stats = sim_adapt.sanitize_sim_pool(S["emb"], S["label"])
    gap = sim_adapt.estimate_real_gap(sim_X, R["unlabeled_night_rain_emb"])
    sim_X = sim_adapt.apply_targeted_dr(sim_X, gap, seed=12)
    return np.vstack([G["emb"][kept], sim_X]), np.concatenate([G["label"][kept], sim_y]), {
        "label_trust": trust_stats, "dedup": dedup_stats, "sim": sim_stats,
    }


def evaluate_pool(pack, synth_X, synth_y):
    R = pack.real
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, slices = R["emb"][hv], R["label"][hv], R["slice_id"][hv]
    sweep, heads = [], {}
    for alpha in ALPHAS:
        X, y, weights = mixing.make_same_budget_mix(X_tr, y_tr, synth_X, synth_y, alpha)
        head = train_detector_head(X, y, weights)
        heads[alpha] = head
        metrics = audit.slice_metrics(y_va, head.predict_proba(X_va), slices)
        sweep.append({"alpha": alpha,
                      "night_rain_recall": metrics["per_slice"]["night_rain"]["recall"],
                      "day_clear_f1": metrics["per_slice"]["day_clear"]["f1"],
                      "day_clear_recall": metrics["per_slice"]["day_clear"]["recall"]})
    selection = mixing.select_mix_ratio(sweep, max_day_drop=0.04)
    probs = heads[selection["selected_alpha"]].predict_proba(X_va)
    calibration = mixing.calibrate_decision_threshold(y_va, probs, slices)
    metrics = audit.slice_metrics(y_va, probs, slices, calibration["threshold"])
    return {"synth_samples": len(synth_y), "total_training_weight": len(y_tr),
            "positive_synth_samples": int(np.count_nonzero(synth_y == 1)),
            "sweep": sweep, "selection": selection, "calibration": calibration,
            "calibrated_per_slice": metrics["per_slice"],
            "ece": mixing.expected_calibration_error(y_va, probs)}


def plot_comparison(experiments, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for name, result in experiments.items():
        rows = result["sweep"]
        axes[0].plot([r["alpha"] for r in rows], [r["night_rain_recall"] for r in rows],
                     marker="o", label=name)
        axes[1].plot([r["alpha"] for r in rows], [r["day_clear_f1"] for r in rows],
                     marker="o", label=name)
    baseline = next(iter(experiments.values()))["sweep"][0]["day_clear_f1"]
    axes[1].axhline(baseline - 0.04, linestyle="--", color="gray", label="F1 guard")
    for ax, title in zip(axes, ("Night rain recall (threshold = 0.50)", "Day clear F1 (threshold = 0.50)")):
        ax.set(title=title, xlabel="Synthetic weight alpha", ylim=(0, 1.02))
        ax.grid(alpha=0.25)
        ax.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
