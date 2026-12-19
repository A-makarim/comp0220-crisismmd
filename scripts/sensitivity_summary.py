"""Summarise the sensitivity check of the fixed settings (validation macro-F1 only).

Reads results/tables/experiments.csv and writes results/tables/sensitivity.csv. Each
setting is compared with the final runs of the same task; test scores are not used.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisismmd.paths import TABLES_DIR  # noqa: E402

# (task, variant, what it changes); the first row of each task is the reference
ROWS = [
    ("A", "", "final model"),
    ("A", "small", "50 filters, 128 head units"),
    ("A", "large", "200 filters, 512 head units"),
    ("A", "lr0.0003", "learning rate 0.0003"),
    ("A", "lr0.003", "learning rate 0.003"),
    ("A", "drop0.3", "dropout 0.3"),
    ("A", "drop0.7", "dropout 0.7"),
    ("A", "minfreq1", "vocabulary: all training tokens"),
    ("A", "minfreq5", "vocabulary: at least 5 occurrences"),
    ("B", "weighted", "class weights (final model)"),
    ("B", "", "no intervention"),
    ("B", "sampler", "weighted sampler"),
]


def main() -> None:
    runs = pd.read_csv(TABLES_DIR / "experiments.csv", dtype={"variant": str}, keep_default_na=False)
    runs = runs[(runs["model"] == "fusion_cnn") & (runs["run_type"] != "debug")]
    reference: dict[str, float] = {}
    rows = []
    for task, variant, change in ROWS:
        sub = runs[(runs["task"] == task) & (runs["variant"] == variant)].sort_values("seed")
        if sub["seed"].tolist() != [0, 1, 2]:
            raise ValueError(f"{task}/{variant or 'reference'}: expected seeds 0, 1, 2, found {sub['seed'].tolist()}")
        mean = sub["val_macro_f1"].mean()
        reference.setdefault(task, mean)
        rows.append({
            "task": task, "variant": variant, "setting": change,
            "trainable_params": int(sub["trainable_params"].iloc[0]),
            "val_macro_f1_mean": round(mean, 4),
            "val_macro_f1_std": round(sub["val_macro_f1"].std(ddof=1), 4),
            "diff_to_final": round(mean - reference[task], 4),
            "best_epochs": "/".join(str(e) for e in sub["best_epoch"]),
            "train_time_s_mean": round(sub["train_time_s"].mean(), 1),
            "energy_wh_total": round(sub["energy_kwh"].sum() * 1000, 3),
        })
    table = pd.DataFrame(rows)
    table.to_csv(TABLES_DIR / "sensitivity.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
