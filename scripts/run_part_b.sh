#!/usr/bin/env bash
# Part B (five-class humanitarian): final runs with seeds 0, 1, 2.
# FUSION is the fusion encoder chosen on Part A *validation* macro-F1; the imbalance
# comparison keeps this architecture and its training budget fixed.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
FUSION=${FUSION:-fusion_cnn}

"$PY" scripts/run_experiment.py --task B --model majority --seeds 0 --run-type final \
    --purpose "Part B majority-class baseline"

for model in text_cnn image_mlp "$FUSION"; do
    "$PY" scripts/run_experiment.py --task B --model "$model" --seeds 0 1 2 --run-type final \
        --purpose "Part B final comparison (cross-entropy)"
done

"$PY" scripts/run_experiment.py --task B --model "$FUSION" --class-weights --seeds 0 1 2 --run-type final \
    --purpose "Part B imbalance intervention: inverse-frequency class weights"

"$PY" scripts/summarise_results.py --task B
