"""Aggregate final runs into report tables and figures.

* results/tables/summary_<task>.csv   mean and std over seeds for each configuration
* results/figures/confusion_<task>_<config>.png
      confusion matrix of the seed with the median validation macro-F1, chosen
      before looking at test results, as required by the brief
* results/figures/curves_<task>_<config>.png   train/validation loss and validation macro-F1

Usage:
    python scripts/summarise_results.py [--task A B]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisismmd.data import get_task  # noqa: E402
from crisismmd.paths import FIGURES_DIR, RESULTS_DIR, TABLES_DIR  # noqa: E402

METRICS = ["val_macro_f1", "test_macro_f1", "test_accuracy", "test_weighted_f1",
           "test_pos_precision", "test_pos_recall", "train_time_s", "energy_kwh", "emissions_kg"]


def config_name(row: pd.Series) -> str:
    return f"{row['model']}_{row['variant']}" if isinstance(row["variant"], str) and row["variant"] else row["model"]


def median_seed_run(group: pd.DataFrame) -> pd.Series:
    """Run whose validation macro-F1 is the median of the group (lower middle for even counts)."""
    ordered = group.sort_values("val_macro_f1").reset_index(drop=True)
    return ordered.iloc[(len(ordered) - 1) // 2]


def plot_confusion(matrix: np.ndarray, classes: tuple[str, ...], title: str, path: Path) -> None:
    short = [c.replace("not_", "not\n").replace("_", " ").replace(" and ", " & ") for c in classes]
    fig, ax = plt.subplots(figsize=(0.75 * len(classes) + 1.3, 0.6 * len(classes) + 0.9))
    norm = matrix / matrix.sum(axis=1, keepdims=True).clip(min=1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{matrix[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.6 else "#1f2933")
    ax.set_xticks(range(len(classes)), short, rotation=35 if len(classes) > 2 else 0, ha="right" if len(classes) > 2 else "center", fontsize=7)
    ax.set_yticks(range(len(classes)), short, fontsize=7)
    ax.set_xlabel("Predicted", fontsize=7.5)
    ax.set_ylabel("True", fontsize=7.5)
    ax.set_title(title, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_curves(histories: dict[int, list[dict]], path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.6, 2.2))
    for seed, hist in sorted(histories.items()):
        if not hist:
            continue
        ep = [h["epoch"] for h in hist]
        ax1.plot(ep, [h["train_loss"] for h in hist], color="#1f77b4", alpha=0.35 + 0.2 * seed)
        ax1.plot(ep, [h["val_loss"] for h in hist], color="#d62728", alpha=0.35 + 0.2 * seed, linestyle="--")
        ax2.plot(ep, [h["val_macro_f1"] for h in hist], color="#2ca02c", alpha=0.35 + 0.2 * seed, label=f"seed {seed}")
    ax1.set_title("Loss (solid: train, dashed: validation)", fontsize=7.5)
    ax2.set_title("Validation macro-F1", fontsize=7.5)
    for ax in (ax1, ax2):
        ax.set_xlabel("Epoch", fontsize=7.5)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
    ax2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def summarise(task_key: str, runs: pd.DataFrame) -> pd.DataFrame:
    task = get_task(task_key)
    final = runs[(runs["task"] == task_key) & (runs["run_type"] == "final")].copy()
    if final.empty:
        print(f"no final runs for task {task_key}")
        return pd.DataFrame()
    final["config"] = final.apply(config_name, axis=1)

    rows = []
    for config, group in final.groupby("config", sort=False):
        row = {"config": config, "seeds": len(group), "trainable_params": int(group["trainable_params"].iloc[0])}
        for m in METRICS:
            values = pd.to_numeric(group[m], errors="coerce")
            row[f"{m}_mean"] = values.mean()
            row[f"{m}_std"] = values.std(ddof=1) if len(values) > 1 else 0.0

        chosen = median_seed_run(group)
        row["median_run"] = chosen["experiment_id"]
        metrics = json.loads((RESULTS_DIR / "runs" / chosen["experiment_id"] / "metrics.json").read_text())
        plot_confusion(np.array(metrics["test"]["confusion_matrix"]), task.classes,
                       f"Task {task_key}: {config} (seed {chosen['seed']}, test)",
                       FIGURES_DIR / f"confusion_{task_key}_{config}.png")
        histories = {
            int(r["seed"]): json.loads((RESULTS_DIR / "runs" / r["experiment_id"] / "history.json").read_text())
            for _, r in group.iterrows()
        }
        if any(histories.values()):  # the majority baseline has no training curve
            plot_curves(histories, FIGURES_DIR / f"curves_{task_key}_{config}.png")
        rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(TABLES_DIR / f"summary_{task_key}.csv", index=False, float_format="%.4f")
    show = table[["config", "seeds", "val_macro_f1_mean", "test_macro_f1_mean", "test_macro_f1_std",
                  "test_accuracy_mean", "trainable_params"]]
    print(f"\nTask {task_key}\n" + show.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", nargs="+", default=["A", "B"], choices=["A", "B"])
    args = parser.parse_args()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(TABLES_DIR / "experiments.csv", dtype={"variant": str}, keep_default_na=False)
    for key in args.task:
        summarise(key, runs)


if __name__ == "__main__":
    main()
