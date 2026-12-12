#!/usr/bin/env bash
# Part A (binary informativeness): final runs with seeds 0, 1, 2.
# The majority baseline is deterministic, so a single run is enough.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}

"$PY" scripts/run_experiment.py --task A --model majority --seeds 0 --run-type final \
    --purpose "Part A majority-class baseline"

for model in text_cnn text_bilstm image_mlp fusion_cnn fusion_bilstm; do
    "$PY" scripts/run_experiment.py --task A --model "$model" --seeds 0 1 2 --run-type final \
        --purpose "Part A final comparison"
done

"$PY" scripts/summarise_results.py --task A
