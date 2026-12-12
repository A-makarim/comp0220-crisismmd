"""Canonical project paths, resolved relative to the repository root."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "CrisisMMD_v2.0"
SPLITS_DIR = DATA_DIR / "splits"

CACHE_DIR = ROOT / "cache"
CHECKPOINT_DIR = ROOT / "checkpoints"

RESULTS_DIR = ROOT / "results"
RUN_LOG = RESULTS_DIR / "runs" / "runs.csv"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
