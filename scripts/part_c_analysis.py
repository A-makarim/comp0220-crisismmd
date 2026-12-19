"""Summarise Part C1 (missing modalities): tables and a robustness figure.

Outputs:
* results/tables/summary_C.csv          mean and std of test macro-F1 per variant and condition
* results/tables/tuning_C.csv           validation-only tuning of the modality-dropout rate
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
from crisismmd.paths import FIGURES_DIR, TABLES_DIR  # noqa: E402

CONDITIONS = ["complete", "text_25", "text_50", "image_25", "image_50"]
LABELS = {"complete": "complete", "text_25": "25% text\nmissing", "text_50": "50% text\nmissing",
          "image_25": "25% images\nmissing", "image_50": "50% images\nmissing"}
NAMES = {"baseline": "Simple fusion (baseline)", "dropout": "Modality dropout + indicators",
         "dropout_no_indicators": "Modality dropout, no indicators (ablation)"}
COLOURS = {"baseline": "#7f7f7f", "dropout": "#1f77b4", "dropout_no_indicators": "#ff7f0e"}


def affected_only(final: pd.DataFrame) -> pd.DataFrame:
    """Macro-F1 restricted to test examples whose text or image was removed.

    Condition-level scores mix affected and unaffected examples (75% of the examples
    are complete in a 25%-missing condition), which dilutes differences between models.
    """
    from crisismmd.metrics import macro_f1
    from crisismmd.paths import PREDICTIONS_DIR

    rows = []
    for _, run in final.iterrows():
        preds = pd.read_csv(PREDICTIONS_DIR / f"{run['experiment_id']}_test.csv")
        for condition in CONDITIONS[1:]:
            modality = condition.split("_")[0]
            sub = preds[(preds["condition"] == condition) & (preds[f"{modality}_avail"] == 0)]
            rows.append({"variant": run["variant"], "seed": run["seed"], "condition": condition,
                         "n": len(sub), "macro_f1": macro_f1(sub["label"], sub["pred"], 2)})
    long = pd.DataFrame(rows)
    return (long.groupby(["variant", "condition"], sort=False)
                .agg(n=("n", "first"), macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"))
                .reset_index())


def affected_significance(final: pd.DataFrame, n_resamples: int = 2000) -> pd.DataFrame:
    """Paired bootstrap of the proposed model's gain on the examples that lost a modality.

    Each resample draws test tweets once and applies them to every condition, seed and
    variant. The row ``average`` is the mean gain over the four missing-input conditions.
    """
    from crisismmd.metrics import macro_f1
    from crisismmd.paths import PREDICTIONS_DIR

    conditions = CONDITIONS[1:]
    y, affected, preds = None, {}, {}
    for _, run in final.iterrows():
        table = pd.read_csv(PREDICTIONS_DIR / f"{run['experiment_id']}_test.csv")
        for c in conditions:
            sub = table[table["condition"] == c]
            mask = sub[f"{c.split('_')[0]}_avail"].to_numpy() == 0
            if y is None:
                y = sub["label"].to_numpy()
            if not (np.array_equal(y, sub["label"]) and np.array_equal(affected.setdefault(c, mask), mask)):
                raise ValueError(f"{run['experiment_id']}: examples or masks differ between runs")
            preds.setdefault((run["variant"], c), []).append(sub["pred"].to_numpy())

    def gains(idx: np.ndarray, other: str) -> list[float]:
        out = []
        for c in conditions:
            rows = idx[affected[c][idx]]
            score = {v: np.mean([macro_f1(y[rows], p[rows], 2) for p in preds[v, c]]) for v in ("dropout", other)}
            out.append(score["dropout"] - score[other])
        return [*out, float(np.mean(out))]

    rows = []
    for other in ("baseline", "dropout_no_indicators"):
        rng = np.random.default_rng(0)
        observed = gains(np.arange(len(y)), other)
        samples = np.array([gains(rng.integers(0, len(y), len(y)), other) for _ in range(n_resamples)])
        low, high = np.percentile(samples, [2.5, 97.5], axis=0)
        for c, d, lo, hi in zip([*conditions, "average"], observed, low, high):
            rows.append({"comparison": f"dropout - {other}", "condition": c, "macro_f1_diff": d,
                         "ci95_low": lo, "ci95_high": hi, "significant": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)


def main() -> None:
    runs = pd.read_csv(TABLES_DIR / "part_c_runs.csv")

    tuning = runs[(runs["run_type"] == "exploratory") & (runs["variant"] == "dropout")]
    tuning[["experiment_id", "modality_dropout", *[f"dev_{c}" for c in CONDITIONS], "dev_mean"]].to_csv(
        TABLES_DIR / "tuning_C.csv", index=False)
    print("tuning (validation only):")
    print(tuning[["modality_dropout", "dev_mean"]].to_string(index=False))

    final = runs[runs["run_type"] == "final"]
    rows = []
    for variant in NAMES:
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

    affected = affected_only(final)
    affected.to_csv(TABLES_DIR / "affected_only_C.csv", index=False, float_format="%.4f")
    print("\ntest macro-F1 on the examples that actually lost a modality (mean of 3 seeds):")
    print(affected.pivot(index="variant", columns="condition", values="macro_f1_mean")
                  .reindex(columns=CONDITIONS[1:]).to_string(float_format=lambda x: f"{x:.4f}"))

    gains = affected_significance(final)
    gains.to_csv(TABLES_DIR / "significance_C.csv", index=False, float_format="%.4f")
    print("\ngain of modality dropout + indicators on affected examples (paired bootstrap):")
    print(gains.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))

    fig, ax = plt.subplots(figsize=(9, 3.6))
    width = 0.8 / len(table)
    x = np.arange(len(CONDITIONS))
    for k, (_, r) in enumerate(table.iterrows()):
        means = [r[f"test_{c}_mean"] for c in CONDITIONS]
        stds = [r[f"test_{c}_std"] for c in CONDITIONS]
        ax.bar(x + (k - (len(table) - 1) / 2) * width, means, width, yerr=stds, capsize=2,
               color=COLOURS[r["variant"]], label=NAMES[r["variant"]])
    ax.set_xticks(x, [LABELS[c] for c in CONDITIONS], fontsize=8)
    ax.set_ylabel("Test macro-F1 (mean ± std, 3 seeds)")
    lo = min(table[[f"test_{c}_mean" for c in CONDITIONS]].min()) - 0.05
    ax.set_ylim(max(0, lo), 0.9)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.14), frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "missing_modalities_C.png", dpi=200)
    print(f"\nsaved {FIGURES_DIR / 'missing_modalities_C.png'}")


if __name__ == "__main__":
    main()
