"""Calibration of the final Part A and B models, before and after temperature scaling.

For every final run the saved validation and test probabilities are read (no retraining).
One temperature per run is fitted on the validation split by NLL (Guo et al., 2017) and
applied to the test probabilities; it does not change any prediction, only the confidence.

Outputs:
* results/tables/calibration.csv          one row per run: temperature, ECE, NLL, Brier
* results/tables/calibration_summary.md   mean and std over the three seeds
* results/figures/calibration.png         reliability diagrams (test, seeds pooled)

Usage:
    python scripts/calibration_analysis.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisismmd.data import get_task  # noqa: E402
from crisismmd.metrics import (  # noqa: E402
    apply_temperature,
    brier_score,
    expected_calibration_error,
    fit_temperature,
    negative_log_likelihood,
    reliability_bins,
)
from crisismmd.paths import FIGURES_DIR, PREDICTIONS_DIR, TABLES_DIR  # noqa: E402

SEEDS = (0, 1, 2)
N_BINS = 15
MIN_BIN = 20  # bins with fewer test predictions are not drawn (still counted in the ECE)
RARE = "affected_individuals"
STYLE = {  # same colours and markers as the per-event figure
    "text_cnn": ("text", "#257de0", "o"),
    "image_mlp": ("image", "#f47230", "s"),
    "fusion_cnn": ("fusion", "#00b894", "D"),
}
CONFIGS = {
    "A": ("text_cnn", "text_bilstm", "image_mlp", "fusion_cnn", "fusion_bilstm"),
    "B": ("text_cnn", "image_mlp", "fusion_cnn", "fusion_cnn_weighted"),
}


def load_probs(task_key: str, config: str, seed: int, split: str) -> tuple[np.ndarray, np.ndarray]:
    classes = get_task(task_key).classes
    # Only final runs have test predictions; their id also picks the matching dev file
    # (debug runs such as R002 left dev predictions only).
    matches = sorted(PREDICTIONS_DIR.glob(f"R*-{task_key}-{config}-s{seed}_test.csv"))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one final run for {task_key}/{config}/s{seed}")
    df = pd.read_csv(PREDICTIONS_DIR / matches[0].name.replace("_test.csv", f"_{split}.csv"))
    probs = df[[f"p_{c}" for c in classes]].to_numpy(dtype=float)
    probs /= probs.sum(axis=1, keepdims=True)  # files are rounded to 6 decimals
    return probs, df["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()


def scores(probs: np.ndarray, y: np.ndarray) -> dict:
    return {
        "ece": expected_calibration_error(probs, y, N_BINS),
        "nll": negative_log_likelihood(probs, y),
        "brier": brier_score(probs, y),
        "mean_confidence": float(probs.max(axis=1).mean()),
        "accuracy": float((probs.argmax(axis=1) == y).mean()),
    }


def analyse() -> tuple[pd.DataFrame, dict]:
    rows, pooled = [], {}
    for task_key, configs in CONFIGS.items():
        for config in configs:
            test_raw, test_scaled, test_y = [], [], []
            for seed in SEEDS:
                dev_p, dev_y = load_probs(task_key, config, seed, "dev")
                test_p, y = load_probs(task_key, config, seed, "test")
                t = fit_temperature(dev_p, dev_y)
                scaled = apply_temperature(test_p, t)
                before, after = scores(test_p, y), scores(scaled, y)
                rows.append({
                    "task": task_key, "config": config, "seed": seed, "temperature": round(t, 3),
                    **{f"{k}_before": round(v, 4) for k, v in before.items()},
                    **{f"{k}_after": round(v, 4) for k, v in after.items() if k != "accuracy"},
                })
                test_raw.append(test_p)
                test_scaled.append(scaled)
                test_y.append(y)
            pooled[(task_key, config)] = (np.concatenate(test_raw), np.concatenate(test_scaled),
                                          np.concatenate(test_y))
    return pd.DataFrame(rows), pooled


def summarise(table: pd.DataFrame) -> pd.DataFrame:
    cols = ["temperature", "accuracy_before", "mean_confidence_before", "ece_before", "ece_after",
            "nll_before", "nll_after", "brier_before", "brier_after"]
    agg = table.groupby(["task", "config"], sort=False)[cols].agg(["mean", "std"])
    out = pd.DataFrame(index=agg.index)
    for c in cols:
        out[c] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(agg[(c, "mean")], agg[(c, "std")])]
    return out.reset_index()


def rare_class_mass(pooled: dict) -> pd.DataFrame:
    """Part B: mean predicted probability of the rarest class against its test frequency."""
    classes = get_task("B").classes
    k = classes.index(RARE)
    rows = []
    for (task_key, config), (raw, scaled, y) in pooled.items():
        if task_key == "B":
            rows.append({"config": config, "test_frequency": round(float((y == k).mean()), 4),
                         "mean_p_before": round(float(raw[:, k].mean()), 4),
                         "mean_p_after": round(float(scaled[:, k].mean()), 4)})
    return pd.DataFrame(rows)


def plot(pooled: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.9))
    for ax, task_key in zip(axes, ("A", "B")):
        ax.plot([0, 1], [0, 1], color="#9c9c9c", linestyle="--", linewidth=1, zorder=1)
        for config, (label, colour, marker) in STYLE.items():
            raw, _, y = pooled[(task_key, config)]
            bins = reliability_bins(raw, y, N_BINS)
            keep = bins["count"] >= MIN_BIN
            ece = expected_calibration_error(raw, y, N_BINS)
            ax.plot(bins["confidence"][keep], bins["accuracy"][keep], marker=marker, color=colour,
                    markersize=4, markeredgecolor="white", markeredgewidth=0.6, linewidth=1.2,
                    label=f"{label} (ECE {ece:.3f})", zorder=3)
        lo = 0.5 if task_key == "A" else 0.2
        ax.set_xlim(lo, 1.0)
        ax.set_ylim(lo, 1.0)
        ax.set_aspect("equal")
        ax.set_title(f"Part {task_key}", fontsize=8)
        ax.set_xlabel("confidence", fontsize=7.5)
        ax.set_ylabel("accuracy", fontsize=7.5)
        ax.tick_params(labelsize=7)
        ax.grid(color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(fontsize=6.5, frameon=False, loc="upper left")
        ax.text(0.98, 0.03, "below the diagonal:\noverconfident", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=6.5, color="#6b6b6b")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    table, pooled = analyse()
    summary = summarise(table)
    rare = rare_class_mass(pooled)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES_DIR / "calibration.csv", index=False)
    (TABLES_DIR / "calibration_summary.md").write_text(
        "Test split, mean ± std over seeds; temperature fitted on the validation split.\n\n"
        + summary.to_markdown(index=False)
        + f"\n\nPart B, class {RARE}: mean predicted probability vs test frequency (seeds pooled).\n\n"
        + rare.to_markdown(index=False) + "\n",
        encoding="utf-8",
    )
    plot(pooled, FIGURES_DIR / "calibration.png")
    print(summary.to_string(index=False))
    print(rare.to_string(index=False))


if __name__ == "__main__":
    main()
