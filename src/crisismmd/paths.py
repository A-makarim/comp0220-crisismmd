"""Canonical project paths, resolved relative to the repository root.

Outputs go to ``results/`` and ``checkpoints/`` by default. A reproduction can write
somewhere else (so that its runs are not mixed with the committed ones) by setting
``CRISISMMD_RESULTS`` and ``CRISISMMD_CHECKPOINTS``; relative paths are taken from the
repository root.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _dir_from_env(name: str, default: str) -> Path:
    path = Path(os.environ.get(name) or default)
    return path if path.is_absolute() else ROOT / path


DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "CrisisMMD_v2.0"
SPLITS_DIR = DATA_DIR / "splits"

CACHE_DIR = ROOT / "cache"
CHECKPOINT_DIR = _dir_from_env("CRISISMMD_CHECKPOINTS", "checkpoints")

RESULTS_DIR = _dir_from_env("CRISISMMD_RESULTS", "results")
RUN_LOG = RESULTS_DIR / "runs" / "runs.csv"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
