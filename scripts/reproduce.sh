#!/usr/bin/env bash
# Reproduce the results with one command, without touching the committed results/.
#
#   bash scripts/reproduce.sh quick   # rebuild every table from the saved run log and
#                                     # predictions (needs only the label splits; 1-4 min CPU)
#   bash scripts/reproduce.sh train   # re-train every final configuration from the committed
#                                     # image features, no image download
#   bash scripts/reproduce.sh full    # download the data, extract features, train every
#                                     # final configuration and re-run all analyses
#                                     # (~1.4 GB download, ~20 min on an RTX 4050)
#
# All modes finish by comparing the new tables with the committed ones
# (scripts/compare_results.py). Outputs go to $OUT (default results_repro/) and,
# for the full mode, checkpoints to $OUT/checkpoints.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
MODE=${1:-quick}
OUT=${OUT:-results_repro}

export CRISISMMD_RESULTS="$OUT"
export CRISISMMD_CHECKPOINTS="$OUT/checkpoints"
export PYTHON="$PY"

step() { printf '\n=== %s\n' "$*"; }

# Only ever delete a directory that this script created: it leaves a marker file there.
MARKER=".crisismmd-reproduction"
fresh_out() {
    if [[ -e "$OUT" ]]; then
        if [[ ! -f "$OUT/$MARKER" ]]; then
            echo "$OUT exists but was not created by reproduce.sh; refusing to overwrite it" >&2
            exit 1
        fi
        rm -rf -- "$OUT"
    fi
    mkdir -p "$OUT"
    touch "$OUT/$MARKER"
}

case "$MODE" in
quick)
    step "label splits"
    "$PY" scripts/download_data.py --splits-only
    step "copying the run log and saved predictions to $OUT/"
    fresh_out
    mkdir -p "$OUT/tables"
    cp -r results/runs results/predictions "$OUT/"
    # written by the training scripts, read by the analyses
    cp results/tables/experiments.csv results/tables/part_c_runs.csv "$OUT/tables/"
    TOL=${TOL:-0.0005}   # only rounding differences are expected
    ;;
train|full)
    fresh_out
    step "data and image features"
    if [[ "$MODE" == full ]]; then
        "$PY" scripts/download_data.py
        "$PY" scripts/extract_image_features.py
    else
        "$PY" scripts/download_data.py --splits-only   # features come from cache/
    fi
    step "Part A"
    bash scripts/run_part_a.sh
    step "Part B"
    FUSION=fusion_cnn bash scripts/run_part_b.sh
    step "Part C1"
    bash scripts/run_part_c.sh
    TOL=${TOL:-0.02}     # rounding differs between devices, see scripts/device_check.py
    ;;
*)
    echo "usage: bash scripts/reproduce.sh [quick|train|full]" >&2
    exit 2
    ;;
esac

step "summary tables"
"$PY" scripts/summarise_results.py --task A
"$PY" scripts/summarise_results.py --task B
step "analyses"
"$PY" scripts/part_b_analysis.py
"$PY" scripts/part_c_analysis.py
"$PY" scripts/significance.py
"$PY" scripts/per_event_analysis.py
"$PY" scripts/calibration_analysis.py
"$PY" scripts/robustness_checks.py
if [[ "$MODE" == quick ]]; then
    SKIP=shortcut_mora.csv
    "$PY" scripts/sensitivity_summary.py   # its 27 runs are not repeated by the other modes
else
    SKIP=sensitivity.csv
    "$PY" scripts/shortcut_test.py         # needs the checkpoints of every run
fi
if [[ "$MODE" == full ]]; then
    "$PY" scripts/fusion_case_study.py --task A   # shows the images
fi
"$PY" scripts/environmental_report.py

step "comparison with the committed results (tolerance $TOL)"
"$PY" scripts/compare_results.py "$OUT" --tol "$TOL" --skip "$SKIP"
