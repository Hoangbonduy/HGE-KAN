#!/usr/bin/env bash
# Frozen v1 Own + independent OT -> MUFL / OT -> HUFL residual Linear heads.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1
PYTHON=${PYTHON:-python}
OUTPUT_DIR=${OUTPUT_DIR:-"$ROOT/logs/v1_pair_residual_linear"}
mkdir -p "$OUTPUT_DIR"
SCRIPT="$ROOT/scripts/train_pair_residuals.py"
CHECKPOINT="$ROOT/checkpoints/v1/checkpoint.pth"
PROJECT_ROOT="$ROOT"
EXTRA_ARGS=()
if [[ "$PYTHON" == *.exe ]]; then
  PREPARED="$OUTPUT_DIR/prepared_data.npz"
  "${DATA_PYTHON:-python}" scripts/prepare_residual_data.py --output "$PREPARED"
  SCRIPT=$(wslpath -w "$SCRIPT")
  CHECKPOINT=$(wslpath -w "$CHECKPOINT")
  PROJECT_ROOT=$(wslpath -w "$ROOT")
  EXTRA_ARGS+=(--prepared-data "$(wslpath -w "$PREPARED")")
  NATIVE_OUTPUT=$(wslpath -w "$OUTPUT_DIR")
else
  NATIVE_OUTPUT="$OUTPUT_DIR"
fi
"$PYTHON" -u "$SCRIPT" \
  --project-root "$PROJECT_ROOT" \
  --checkpoint "$CHECKPOINT" \
  --output-dir "$NATIVE_OUTPUT" \
  --backend "${GPU_BACKEND:-auto}" \
  --batch-size 32 \
  --learning-rate 0.001 \
  --train-epochs 100 \
  --patience 10 \
  --seed 2021 "${EXTRA_ARGS[@]}" "$@" 2>&1 | tee "$OUTPUT_DIR/run.log"
