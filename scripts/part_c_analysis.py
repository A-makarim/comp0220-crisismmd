"""Summarise Part C1 (missing modalities): tables, bootstrap and a figure.

Outputs:
* results/tables/summary_C.csv          mean and std of test macro-F1 per variant and condition
* results/tables/tuning_C.csv           validation-only tuning of the modality-dropout rate
* results/tables/affected_only_C.csv    scores on the examples that lost a modality
* results/tables/significance_C.csv     paired bootstrap between variants on those examples
* results/figures/missing_modalities_C.png

Usage:
    python scripts/part_c_analysis.py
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
from crisismmd.metrics import macro_f1  # noqa: E402
from crisismmd.paths import FIGURES_DIR, PREDICTIONS_DIR, TABLES_DIR  # noqa: E402

CONDITIONS = ["complete", "text_25", "text_50", "image_25", "image_50"]
LABELS = {"complete": "complete", "text_25": "25% text\nmissing", "text_50": "50% text\nmissing",
          "image_25": "25% images\nmissing", "image_50": "50% images\nmissing"}
NAMES = {"baseline": "Fusion (baseline)", "baseline_no_indicators": "Fusion, no indicators",
         "dropout": "Dropout + indicators", "dropout_no_indicators": "Dropout, no indicators",
         "switch": "Single model of the remaining input"}
VARIANTS = [v for v in NAMES if v != "switch"]
COLOURS = {"baseline": "#7f7f7f", "baseline_no_indicators": "#c4c4c4", "dropout": "#1f77b4",
           "dropout_no_indicators": "#ff7f0e", "switch": "#2ca02c"}
MISSING = CONDITIONS[1:]
# (A, B): the bootstrap reports A - B. The first pair is the stated hypothesis; the others
# separate the effect of modality dropout from that of the indicators.
COMPARISONS = [
    ("dropout", "baseline"),
    ("dropout_no_indicators", "baseline_no_indicators"),
    ("dropout_no_indicators", "baseline"),
    ("dropout_no_indicators", "dropout"),
    ("baseline_no_indicators", "baseline"),
    ("dropout_no_indicators", "switch"),
]


def load_test_predictions(final: pd.DataFrame) -> tuple[np.ndarray, dict, dict]:
    """Labels, the examples affected by each condition, and predictions[variant, condition][seed]."""
    y, affected, preds = None, {}, {}
    for _, run in final.sort_values("seed").iterrows():
        table = pd.read_csv(PREDICTIONS_DIR / f"{run['experiment_id']}_test.csv", dtype={"image_id": str})
        for c in MISSING:
            sub = table[table["condition"] == c]
            mask = sub[f"{c.split('_')[0]}_avail"].to_numpy() == 0
            if y is None:
                y, image_ids = sub["label"].to_numpy(), sub["image_id"].to_numpy()
            if not (np.array_equal(y, sub["label"]) and np.array_equal(affected.setdefault(c, mask), mask)):
                raise ValueError(f"{run['experiment_id']}: examples or masks differ between runs")
            preds.setdefault((run["variant"], c), []).append(sub["pred"].to_numpy())

    # Without any fusion: use the Part A image model if the text is missing, and the text model
    # if the image is missing.
    classes = list(get_task("A").classes)
    for config, modality in (("image_mlp", "text"), ("text_cnn", "image")):
        for seed in range(3):
            (path,) = PREDICTIONS_DIR.glob(f"R*-A-{config}-s{seed}_test.csv")
            table = pd.read_csv(path, dtype={"image_id": str})
            if not np.array_equal(table["image_id"], image_ids):
                raise ValueError(f"{path.name}: row order differs")
            for c in MISSING:
                if c.startswith(modality):
                    preds.setdefault(("switch", c), []).append(table["pred"].map(classes.index).to_numpy())
    return y, affected, preds


def affected_only(y: np.ndarray, affected: dict, preds: dict) -> pd.DataFrame:
    """Macro-F1 restricted to test examples whose text or image was removed.

    Condition-level scores mix affected and unaffected examples (75% of the examples
    are complete in a 25%-missing condition), which dilutes differences between models.
    """
    rows = []
    for variant in NAMES:
        scores = np.array([[macro_f1(y[affected[c]], p[affected[c]], 2) for p in preds[variant, c]] for c in MISSING])
        for c, s in [*zip(MISSING, scores), ("average", scores.mean(axis=0))]:
            rows.append({"variant": variant, "condition": c, "n": int(affected[c].sum()) if c in affected else "",
                         "macro_f1_mean": s.mean(), "macro_f1_std": s.std(ddof=1)})
    return pd.DataFrame(rows)


def affected_significance(y: np.ndarray, affected: dict, preds: dict, n_resamples: int = 2000) -> pd.DataFrame:
    """Paired bootstrap on the examples that lost a modality.

    Each resample draws test tweets once and applies them to every condition, seed and
    variant. The row ``average`` is the mean over the four missing-input conditions.
    """
    def scores(idx: np.ndarray) -> np.ndarray:
        out = np.empty((len(NAMES), len(MISSING) + 1))
        for k, variant in enumerate(NAMES):
            for m, c in enumerate(MISSING):
                rows = idx[affected[c][idx]]
                out[k, m] = np.mean([macro_f1(y[rows], p[rows], 2) for p in preds[variant, c]])
        out[:, -1] = out[:, :-1].mean(axis=1)
        return out

    rng = np.random.default_rng(0)
    observed = scores(np.arange(len(y)))
    samples = np.array([scores(rng.integers(0, len(y), len(y))) for _ in range(n_resamples)])
    position = {v: k for k, v in enumerate(NAMES)}
    rows = []
    for a, b in COMPARISONS:
        diff = observed[position[a]] - observed[position[b]]
        low, high = np.percentile(samples[:, position[a]] - samples[:, position[b]], [2.5, 97.5], axis=0)
        for c, d, lo, hi in zip([*MISSING, "average"], diff, low, high):
            rows.append({"comparison": f"{a} - {b}", "condition": c, "macro_f1_diff": d,
                         "ci95_low": lo, "ci95_high": hi, "significant": bool(lo > 0 or hi < 0)})

    # Does the gain from modality dropout depend on the indicators? (difference of the two gains)
    def interaction(s: np.ndarray) -> np.ndarray:
        without = s[..., position["dropout_no_indicators"], :] - s[..., position["baseline_no_indicators"], :]
        return without - (s[..., position["dropout"], :] - s[..., position["baseline"], :])

    low, high = np.percentile(interaction(samples), [2.5, 97.5], axis=0)
    for c, d, lo, hi in zip([*MISSING, "average"], interaction(observed), low, high):
        rows.append({"comparison": "dropout gain without indicators - with indicators", "condition": c,
                     "macro_f1_diff": d, "ci95_low": lo, "ci95_high": hi, "significant": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)


def plot_affected(affected: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 2.5))
    width = 0.84 / len(NAMES)
    order = [*MISSING, "average"]
    for k, variant in enumerate(NAMES):
        sub = affected[affected["variant"] == variant].set_index("condition").loc[order]
        ax.errorbar(np.arange(len(order)) + (k - (len(NAMES) - 1) / 2) * width, sub["macro_f1_mean"],
                    yerr=sub["macro_f1_std"], fmt="o", markersize=4.5, elinewidth=1, capsize=2,
                    color=COLOURS[variant], label=NAMES[variant])
    ax.axvline(len(order) - 1.5, color="#c8c8c8", linewidth=0.8)
    ax.set_xticks(range(len(order)), [LABELS.get(c, "average") for c in order], fontsize=7)
    ax.set_ylabel("Test macro-F1", fontsize=7.5)
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=6.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.24), frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=250)
    plt.close(fig)


def main() -> None:
    runs = pd.read_csv(TABLES_DIR / "part_c_runs.csv")

    tuning = runs[(runs["run_type"] == "exploratory") & (runs["variant"] == "dropout")]
    tuning[["experiment_id", "modality_dropout", *[f"dev_{c}" for c in CONDITIONS], "dev_mean"]].to_csv(
        TABLES_DIR / "tuning_C.csv", index=False)
    print("tuning (validation only):")
    print(tuning[["modality_dropout", "dev_mean"]].to_string(index=False))

    final = runs[runs["run_type"] == "final"]
    rows = []
    for variant in VARIANTS:
        group = final[final["variant"] == variant]
        if group.empty:
            continue
        row = {"variant": variant, "modality_dropout": group["modality_dropout"].iloc[0], "seeds": len(group)}
        for c in [*CONDITIONS, "mean"]:
            row[f"test_{c}_mean"] = group[f"test_{c}"].mean()
            row[f"test_{c}_std"] = group[f"test_{c}"].std(ddof=1)
        row["dev_mean"] = group["dev_mean"].mean()
        row["energy_kwh_total"] = group["energy_kwh"].sum()
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(TABLES_DIR / "summary_C.csv", index=False, float_format="%.4f")
    show = table[["variant", *[f"test_{c}_mean" for c in [*CONDITIONS, "mean"]]]]
    print("\ntest macro-F1 (mean of 3 seeds):")
    print(show.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    y, masks, preds = load_test_predictions(final)
    affected = affected_only(y, masks, preds)
    affected.to_csv(TABLES_DIR / "affected_only_C.csv", index=False, float_format="%.4f")
    print("\ntest macro-F1 on the examples that actually lost a modality (mean of 3 seeds):")
    print(affected.pivot(index="variant", columns="condition", values="macro_f1_mean")
                  .loc[list(NAMES), [*MISSING, "average"]].to_string(float_format=lambda x: f"{x:.4f}"))

    gains = affected_significance(y, masks, preds)
    gains.to_csv(TABLES_DIR / "significance_C.csv", index=False, float_format="%.4f")
    print("\npaired bootstrap on the affected examples:")
    print(gains.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))

    plot_affected(affected, FIGURES_DIR / "missing_modalities_C.png")
    print(f"\nsaved {FIGURES_DIR / 'missing_modalities_C.png'}")


if __name__ == "__main__":
    main()
