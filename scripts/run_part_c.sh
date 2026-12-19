#!/usr/bin/env bash
# Part C1 (missing modalities). Stage 1 tunes the modality-dropout rate on the
# validation conditions only (seed 0); stage 2 runs the final comparison with the
# chosen rate P (default: best mean validation macro-F1 from stage 1).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}

if [[ "${SKIP_TUNING:-0}" != "1" ]]; then
    for p in 0.15 0.3 0.5; do
        "$PY" scripts/run_part_c.py --variant dropout --dropout "$p" --seeds 0 --run-type exploratory \
            --purpose "Part C1 tuning of modality dropout rate (validation only)"
    done
fi

P=${P:-$("$PY" - <<'PYEOF'
import pandas as pd
from crisismmd.paths import TABLES_DIR
runs = pd.read_csv(TABLES_DIR / "part_c_runs.csv")
tuning = runs[(runs.run_type == "exploratory") & (runs.variant == "dropout")]
print(tuning.sort_values("dev_mean").iloc[-1]["modality_dropout"])
PYEOF
)}
echo "modality dropout rate: $P"

"$PY" scripts/run_part_c.py --variant baseline --seeds 0 1 2 --run-type final \
    --purpose "Part C1 baseline: simple fusion"
"$PY" scripts/run_part_c.py --variant baseline_no_indicators --seeds 0 1 2 --run-type final \
    --purpose "Part C1 control: simple fusion without indicators"
"$PY" scripts/run_part_c.py --variant dropout --dropout "$P" --seeds 0 1 2 --run-type final \
    --purpose "Part C1 proposed: modality dropout + availability indicators"
"$PY" scripts/run_part_c.py --variant dropout_no_indicators --dropout "$P" --seeds 0 1 2 --run-type final \
    --purpose "Part C1 ablation: modality dropout without indicators"
