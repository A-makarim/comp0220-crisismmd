"""Per-class analysis for Part B (five-class humanitarian task).

Outputs:
* results/tables/per_class_B.csv     per-class precision/recall/F1 (mean, std over seeds)
                                      and test-set correct counts for every configuration
* results/tables/affected_individuals_B.csv
                                      correct predictions out of the 9 test examples, per seed
* results/tables/weighting_shift_B.csv
                                      correct test predictions per class and seed, plain against
                                      class-weighted loss, with an exact McNemar test
* results/figures/per_class_f1_B.png  per-class F1 for all configurations (with class support)
* results/tables/errors_B.csv         misclassified test examples of the median fusion runs,
                                      used for the error analysis in the report

Usage:
    python scripts/part_b_analysis.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisismmd.data import get_task, load_split  # noqa: E402
from crisismmd.metrics import mcnemar_exact  # noqa: E402
from crisismmd.paths import FIGURES_DIR, PREDICTIONS_DIR, RESULTS_DIR, TABLES_DIR  # noqa: E402

TASK = get_task("B")
RARE = "affected_individuals"
SHORT = {
    "affected_individuals": "affected\nindividuals",
    "infrastructure_and_utility_damage": "infrastructure\n& utility damage",
    "not_humanitarian": "not\nhumanitarian",
    "other_relevant_information": "other relevant\ninformation",
    "rescue_volunteering_or_donation_effort": "rescue, volunteering\nor donation",
}


MODEL_NAMES = {"majority": "Majority", "text_cnn": "Text", "image_mlp": "Image",
               "fusion_cnn": "Fusion, CE", "fusion_cnn_weighted": "Fusion, weighted"}


def final_runs() -> pd.DataFrame:
    runs = pd.read_csv(TABLES_DIR / "experiments.csv", dtype={"variant": str}, keep_default_na=False)
    runs = runs[(runs["task"] == "B") & (runs["run_type"] == "final")].copy()
    runs["config"] = np.where(runs["variant"] != "", runs["model"] + "_" + runs["variant"], runs["model"])
    return runs


def per_class_table(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in runs.iterrows():
        metrics = json.loads((RESULTS_DIR / "runs" / r["experiment_id"] / "metrics.json").read_text())
        for cls, m in metrics["test"]["per_class"].items():
            rows.append({"config": r["config"], "seed": r["seed"], "class": cls, **m})
    long = pd.DataFrame(rows)
    agg = long.groupby(["config", "class"], sort=False).agg(
        support=("support", "first"),
        precision_mean=("precision", "mean"), precision_std=("precision", "std"),
        recall_mean=("recall", "mean"), recall_std=("recall", "std"),
        f1_mean=("f1", "mean"), f1_std=("f1", "std"),
        correct_mean=("correct", "mean"), correct_min=("correct", "min"), correct_max=("correct", "max"),
    ).reset_index()
    agg.to_csv(TABLES_DIR / "per_class_B.csv", index=False, float_format="%.4f")

    rare = long[long["class"] == RARE].pivot(index="config", columns="seed", values="correct")
    rare = rare.astype("Int64")
    rare.columns = [f"seed_{c}" for c in rare.columns]
    rare["support"] = int(long.loc[long["class"] == RARE, "support"].iloc[0])
    rare.to_csv(TABLES_DIR / "affected_individuals_B.csv")
    print("affected_individuals: correct test predictions out of", rare["support"].iloc[0])
    print(rare.drop(columns="support").to_string())
    return agg


def weighting_shift(runs: pd.DataFrame) -> None:
    """How many test examples of each class the weighted loss gains or loses, per seed."""
    ids = runs.set_index(["config", "seed"])["experiment_id"]
    rows = []
    for seed in sorted(runs.loc[runs["config"] == "fusion_cnn", "seed"].unique()):
        plain, weighted = (pd.read_csv(PREDICTIONS_DIR / f"{ids[config, seed]}_test.csv", dtype={"image_id": str})
                           for config in ("fusion_cnn", "fusion_cnn_weighted"))
        if not plain["image_id"].equals(weighted["image_id"]):
            raise ValueError("the runs have different test examples")
        for cls in TASK.classes:
            members = plain["label"] == cls
            a = plain.loc[members, "pred"]
            b = weighted.loc[members, "pred"]
            rows.append({"class": cls, "seed": seed, "support": int(members.sum()), "correct_plain": int((a == cls).sum()),
                         "correct_weighted": int((b == cls).sum()), "change": int((b == cls).sum() - (a == cls).sum()),
                         "mcnemar_p": mcnemar_exact(plain.loc[members, "label"], a, b)["p_value"]})
    shift = pd.DataFrame(rows)
    shift.to_csv(TABLES_DIR / "weighting_shift_B.csv", index=False, float_format="%.4g")
    print("\nchange in correct predictions with class weights (one column per seed):")
    print(shift.pivot(index="class", columns="seed", values="change").to_string())


def plot_per_class(agg: pd.DataFrame) -> None:
    configs = list(dict.fromkeys(agg["config"]))
    classes = list(TASK.classes)
    support = agg.drop_duplicates("class").set_index("class")["support"]
    order = sorted(classes, key=lambda c: -support[c])
    width = 0.8 / len(configs)
    colours = plt.get_cmap("tab10").colors

    fig, ax = plt.subplots(figsize=(5.8, 2.6))
    for k, config in enumerate(configs):
        sub = agg[agg["config"] == config].set_index("class").loc[order]
        x = np.arange(len(order)) + (k - (len(configs) - 1) / 2) * width
        ax.bar(x, sub["f1_mean"], width, yerr=sub["f1_std"].fillna(0), capsize=2,
               label=MODEL_NAMES.get(config, config), color=colours[k % 10])
    ax.set_xticks(np.arange(len(order)), [f"{SHORT[c]}\n(n={support[c]})" for c in order], fontsize=6.5)
    ax.tick_params(axis="y", labelsize=7)
    ax.set_ylabel("Test F1", fontsize=7.5)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=6.5, ncol=len(configs), columnspacing=1.2, handlelength=1.2, loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "per_class_f1_B.png", dpi=200)
    plt.close(fig)


def plot_confusion_pair(classes: tuple[str, ...]) -> None:
    """Test confusion matrices of the median-validation runs: cross-entropy next to class-weighted."""
    summary = pd.read_csv(TABLES_DIR / "summary_B.csv").set_index("config")
    panels = [("fusion_cnn", "Cross-entropy"), ("fusion_cnn_weighted", "Class-weighted")]
    labels = [SHORT.get(c, c.replace("_", " ")) for c in classes]
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.9), sharey=True)
    for ax, (config, title) in zip(axes, panels):
        run_id = summary.loc[config, "median_run"]
        metrics = json.loads((RESULTS_DIR / "runs" / run_id / "metrics.json").read_text())
        matrix = np.array(metrics["test"]["confusion_matrix"])
        share = matrix / matrix.sum(axis=1, keepdims=True).clip(min=1)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, f"{matrix[i, j]}\n{share[i, j]:.0%}", ha="center", va="center", fontsize=6,
                        color="white" if share[i, j] > 0.6 else "#1f2933")
        ax.set_xticks(range(len(classes)), labels, rotation=40, ha="right", fontsize=6.5)
        ax.set_title(f"{title} (seed {run_id.rsplit('-s', 1)[1]})", fontsize=9)
        ax.set_xlabel("Predicted", fontsize=8)
    axes[0].set_yticks(range(len(classes)), labels, fontsize=6.5)
    axes[0].set_ylabel("True", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_B_pair.png", dpi=250)
    plt.close(fig)


def error_pool(runs: pd.DataFrame) -> None:
    """Misclassified test examples of the median-validation fusion runs (CE and weighted)."""
    summary = pd.read_csv(TABLES_DIR / "summary_B.csv")
    test = load_split("B", "test")
    frames = []
    for config in summary["config"]:
        if not config.startswith("fusion"):
            continue
        run_id = summary.loc[summary["config"] == config, "median_run"].iloc[0]
        p = pd.read_csv(PREDICTIONS_DIR / f"{run_id}_test.csv", dtype={"tweet_id": str, "image_id": str})
        wrong = p["pred"] != p["label"]
        conf = p[[f"p_{c}" for c in TASK.classes]].max(axis=1)
        frames.append(pd.DataFrame({
            "config": config, "run": run_id, "tweet_id": p["tweet_id"], "image_id": p["image_id"],
            "event": test["event_name"].values, "label": p["label"], "pred": p["pred"],
            "confidence": conf.round(3), "tweet_text": test["tweet_text"].values, "image": test["image"].values,
        })[wrong])
    errors = pd.concat(frames).sort_values(["config", "confidence"], ascending=[True, False])
    errors.to_csv(TABLES_DIR / "errors_B.csv", index=False)
    print(f"\nerror pool: {len(errors)} misclassified test examples written to errors_B.csv")
    print(errors.groupby(["config", "label", "pred"]).size().sort_values(ascending=False).head(8).to_string())


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    runs = final_runs()
    agg = per_class_table(runs)
    weighting_shift(runs)
    plot_per_class(agg)
    plot_confusion_pair(TASK.classes)
    error_pool(runs)


if __name__ == "__main__":
    main()
