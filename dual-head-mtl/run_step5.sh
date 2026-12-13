#!/bin/bash
# Step 5 launcher: E0 -> E1 -> E1b -> E2 lambda sweep, sequential (one GPU process).
# Primary backbone: SmolLM2-360M (base.yaml). Locked 25k e-SNLI subset.
set -u
cd "$(dirname "$0")"
PY=/c/Users/manaa/Documents/RLresearch/.venv/Scripts/python.exe
LOGDIR=results
mkdir -p "$LOGDIR"

run() {
  name="$1"; cfg="$2"
  echo "=== [$(date +%H:%M:%S)] starting $name ===" >> "$LOGDIR/runner.log"
  "$PY" -u -m src.train --config "configs/$cfg" > "$LOGDIR/$name.log" 2>&1
  echo "=== [$(date +%H:%M:%S)] finished $name (exit $?) ===" >> "$LOGDIR/runner.log"
}

run e0_zero e0.yaml
run e0_3shot e0_3shot.yaml
run e1 e1.yaml
run e1b e1b.yaml
run e2_l01 e2_lambda01.yaml
run e2_l03 e2_lambda03.yaml
run e2_l1 e2_lambda1.yaml
run e2_l3 e2_lambda3.yaml
run e2_l10 e2_lambda10.yaml
echo "=== ALL STEP5 RUNS COMPLETE ===" >> "$LOGDIR/runner.log"
