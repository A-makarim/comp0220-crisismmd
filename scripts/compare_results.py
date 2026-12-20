"""Compare a reproduction's result tables with the committed ones.

For each table the rows are matched on their key columns and every metric column is
compared. Timing, energy and run-id columns are ignored: they differ between machines
and between runs by design.

Usage:
    python scripts/compare_results.py results_repro            # against results/
    python scripts/compare_results.py results_repro --tol 0.02 # looser, e.g. for a full re-run

    python scripts/compare_results.py results_repro --skip shortcut_mora.csv

Exit code 0 if every table is there and within the tolerance, 1 otherwise. Tables named
with --skip may be missing, for modes that do not rebuild them.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# table -> (key columns, metric columns)
TABLES = {
    "summary_A.csv": (["config"], ["val_macro_f1_mean", "test_macro_f1_mean", "test_macro_f1_std",
                                   "test_accuracy_mean", "test_weighted_f1_mean"]),
    "summary_B.csv": (["config"], ["val_macro_f1_mean", "test_macro_f1_mean", "test_macro_f1_std",
                                   "test_accuracy_mean", "test_weighted_f1_mean"]),
    "summary_C.csv": (["variant"], ["test_complete_mean", "test_text_25_mean", "test_text_50_mean",
                                    "test_image_25_mean", "test_image_50_mean", "test_mean_mean"]),
    "per_class_B.csv": (["config", "class"], ["precision_mean", "recall_mean", "f1_mean"]),
    "affected_individuals_B.csv": (["config"], ["seed_0", "seed_1", "seed_2"]),
    "weighting_shift_B.csv": (["class", "seed"], ["correct_plain", "correct_weighted", "mcnemar_p"]),
    "significance.csv": (["task", "system_a", "system_b"], ["macro_f1_diff", "ci95_low", "ci95_high"]),
    "significance_C.csv": (["comparison", "condition"], ["macro_f1_diff", "ci95_low", "ci95_high"]),
    "per_event.csv": (["task", "event"], ["event_prior", "text_cnn_mean", "image_mlp_mean",
                                          "fusion_cnn_mean", "fusion_cnn_weighted_mean"]),
    "calibration.csv": (["task", "config", "seed"], ["temperature", "ece_before", "ece_after"]),
    "robustness.csv": (["check", "task"], ["value", "ci95_low", "ci95_high"]),
    "affected_only_C.csv": (["variant", "condition"], ["macro_f1_mean", "macro_f1_std"]),
    "sensitivity.csv": (["task", "setting"], ["val_macro_f1_mean", "val_macro_f1_std"]),
    "shortcut_mora.csv": (["model", "seed"], ["p_not_inf_original", "p_not_inf_removed",
                                              "flip_rate_token"]),
}


def compare_table(name: str, ref_dir: Path, new_dir: Path, tol: float, skip: bool = False) -> tuple[str, float | None, bool]:
    keys, metrics = TABLES[name]
    ref_path, new_path = ref_dir / name, new_dir / name
    if not new_path.exists():
        if skip:
            return "skipped (not rebuilt in this mode)", None, True
        return "MISSING", None, False
    ref = pd.read_csv(ref_path).set_index(keys)
    new = pd.read_csv(new_path).set_index(keys)
    missing = ref.index.difference(new.index)
    if len(missing):
        return f"{len(missing)} rows missing, e.g. {missing[0]}", None, False
    cols = [c for c in metrics if c in ref.columns]
    a = ref.loc[:, cols].astype(float)
    b = new.loc[ref.index, cols].astype(float)
    diff = (a - b).abs().to_numpy()
    both_nan = np.isnan(a.to_numpy()) & np.isnan(b.to_numpy())
    diff = np.where(both_nan, 0.0, diff)
    worst = float(np.nanmax(diff)) if diff.size else 0.0
    if np.isnan(diff).any():
        return "values missing where the reference has them", worst, False
    ok = worst <= tol
    where = ""
    if not ok:
        i, j = np.unravel_index(np.argmax(diff), diff.shape)
        where = f" at {a.index[i]} / {cols[j]}: {a.iat[i, j]:.4f} vs {b.iat[i, j]:.4f}"
    return ("ok" if ok else "DIFFERS") + where, worst, ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reproduction", type=Path, help="results directory of the reproduction")
    parser.add_argument("--reference", type=Path, default=ROOT / "results")
    parser.add_argument("--tol", type=float, default=0.005,
                        help="largest allowed absolute difference (default 0.005)")
    parser.add_argument("--skip", nargs="*", default=[], choices=list(TABLES), metavar="TABLE",
                        help="tables that may be missing from the reproduction")
    args = parser.parse_args()

    ref_dir, new_dir = args.reference / "tables", args.reproduction / "tables"
    all_ok, compared = True, 0
    print(f"{'table':28s} {'max |diff|':>10s}  status")
    for name in TABLES:
        if not (ref_dir / name).exists():
            continue
        status, worst, ok = compare_table(name, ref_dir, new_dir, args.tol, name in args.skip)
        compared += worst is not None
        all_ok &= ok
        print(f"{name:28s} {'' if worst is None else f'{worst:10.4f}':>10s}  {status}")
    print(f"\n{compared} tables compared, tolerance {args.tol}: "
          f"{'all within tolerance' if all_ok else 'some values differ or are missing'}")
    return 0 if all_ok and compared else 1


if __name__ == "__main__":
    sys.exit(main())
