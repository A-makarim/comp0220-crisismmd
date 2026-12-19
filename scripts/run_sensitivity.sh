#!/usr/bin/env bash
# Sensitivity check of the fixed settings: one change at a time, seeds 0, 1 and 2,
# validation split only. The reference runs are the final ones from run_part_a.sh and
# run_part_b.sh, so run those first.
#
#   bash scripts/run_sensitivity.sh                 # everything (27 runs)
#   bash scripts/run_sensitivity.sh lr dropout      # only some of the settings
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
SETTINGS=${*:-size lr dropout vocab sampler}

run() {  # task, variant, options...
    local task=$1 variant=$2
    shift 2
    "$PY" scripts/run_experiment.py --task "$task" --model fusion_cnn --variant "$variant" "$@" \
        --seeds 0 1 2 --run-type exploratory --purpose "sensitivity check (validation only)"
}

for setting in $SETTINGS; do
    case "$setting" in
    size)
        run A small --cnn-filters 50 --head-hidden 128
        run A large --cnn-filters 200 --head-hidden 512 ;;
    lr)
        run A lr0.0003 --lr 0.0003
        run A lr0.003 --lr 0.003 ;;
    dropout)
        run A drop0.3 --dropout 0.3
        run A drop0.7 --dropout 0.7 ;;
    vocab)
        run A minfreq1 --min-freq 1
        run A minfreq5 --min-freq 5 ;;
    sampler)
        run B sampler --balanced-sampler ;;
    *)
        echo "unknown setting: $setting" >&2
        exit 2 ;;
    esac
done

"$PY" scripts/sensitivity_summary.py
