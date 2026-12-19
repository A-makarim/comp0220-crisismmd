"""Significance tests for the main model comparisons (Parts A and B).

For each pair of configurations, using the saved test-set predictions of the three seeds:
* paired bootstrap of the seed-averaged macro-F1 difference (95% CI, two-sided p-value);
* exact McNemar test per seed on per-example correctness (largest p-value reported).

No model is retrained; the script only reads results/predictions/*_test.csv.

Output: results/tables/significance.csv and results/tables/significance.md

Usage:
    python scripts/significance.py [--resamples 2000]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisismmd.data import get_task  # noqa: E402
from crisismmd.metrics import holm, mcnemar_exact, paired_bootstrap  # noqa: E402
from crisismmd.paths import PREDICTIONS_DIR, TABLES_DIR  # noqa: E402

SEEDS = (0, 1, 2)

# (task, system A, system B); A is the configuration expected to be better
COMPARISONS = [
    ("A", "fusion_cnn", "text_cnn"),
    ("A", "fusion_cnn", "image_mlp"),
    ("A", "fusion_cnn", "fusion_bilstm"),
    ("A", "text_cnn", "text_bilstm"),
    ("A", "text_cnn", "image_mlp"),
    ("B", "fusion_cnn_weighted", "fusion_cnn"),
    ("B", "fusion_cnn", "image_mlp"),
    ("B", "image_mlp", "text_cnn"),
]


def load_predictions(task_key: str, config: str):
    """Return (y_true, [pred per seed]) as class indices, checking the rows line up."""
    classes = get_task(task_key).classes
    index = {c: i for i, c in enumerate(classes)}
    y_true, preds, ids = None, [], None
    for seed in SEEDS:
        matches = sorted(PREDICTIONS_DIR.glob(f"R*-{task_key}-{config}-s{seed}_test.csv"))
        if len(matches) != 1:
            raise FileNotFoundError(f"expected one test prediction file for {task_key}/{config}/s{seed}, found {matches}")
        df = pd.read_csv(matches[0], dtype={"tweet_id": str})
        # the tests treat test rows as independent; multi-image tweets only occur in training
        if df["tweet_id"].duplicated().any():
            raise ValueError(f"{matches[0].name}: a tweet appears more than once in the test split")
        if ids is None:
            ids = df["image_id"].to_numpy()
            y_true = df["label"].map(index).to_numpy()
        elif not np.array_equal(ids, df["image_id"].to_numpy()):
            raise ValueError(f"row order differs in {matches[0].name}")
        preds.append(df["pred"].map(index).to_numpy())
    return y_true, preds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()

    rows = []
    for task_key, a, b in COMPARISONS:
        n_classes = len(get_task(task_key).classes)
        y, preds_a = load_predictions(task_key, a)
        y_b, preds_b = load_predictions(task_key, b)
        assert np.array_equal(y, y_b)
        boot = paired_bootstrap(y, preds_a, preds_b, n_classes, n_resamples=args.resamples)
        mcn = [mcnemar_exact(y, pa, pb) for pa, pb in zip(preds_a, preds_b)]
        rows.append({
            "task": task_key,
            "system_a": a,
            "system_b": b,
            "macro_f1_diff": round(boot["diff"], 4),
            "ci95_low": round(boot["ci_low"], 4),
            "ci95_high": round(boot["ci_high"], 4),
            "bootstrap_p": round(boot["p_value"], 4),
            "mcnemar_max_p": float(f"{max(m['p_value'] for m in mcn):.2g}"),
            "only_a_correct": "/".join(str(m["only_a"]) for m in mcn),
            "only_b_correct": "/".join(str(m["only_b"]) for m in mcn),
            "significant": bool(boot["ci_low"] > 0 or boot["ci_high"] < 0),
        })
        print(f"{task_key}: {a} vs {b}: diff {boot['diff']:+.4f} "
              f"[{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}]")

    table = pd.DataFrame(rows)
    table["significant_holm"] = holm(table["bootstrap_p"].to_numpy())
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES_DIR / "significance.csv", index=False)
    (TABLES_DIR / "significance.md").write_text(table.to_markdown(index=False) + "\n", encoding="utf-8")
    print(f"wrote {TABLES_DIR / 'significance.csv'}")


if __name__ == "__main__":
    main()
