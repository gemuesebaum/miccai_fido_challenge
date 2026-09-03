#!/usr/bin/env bash
# Build the four-specialist ZIP locally and run the official Task-2 evaluator.
set -Eeuo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RUN_ROOT="${RUN_ROOT:-$PROJECT_ROOT/outputs/remote/training}"
CONTROL_RUN_ID="${CONTROL_RUN_ID:-hybrid_specialists_02}"
CHECKPOINT="${CHECKPOINT:-best.pt}"
SUBMISSION_NAME="${SUBMISSION_NAME:-${CONTROL_RUN_ID}__submission}"
CASES="${CASES:-3}"
SCENARIO="${SCENARIO:-}"
BUILD_ONLY="${BUILD_ONLY:-0}"
OUTPUT="$PROJECT_ROOT/outputs/submission/$SUBMISSION_NAME.zip"

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"
python scripts/prepare_four_specialist_submission.py \
  --fundus-vessels "$RUN_ROOT/${CONTROL_RUN_ID}__control_cf_vessels" \
  --fundus-tools "$RUN_ROOT/${CONTROL_RUN_ID}__control_cf_tools" \
  --oct-vessels "$RUN_ROOT/${CONTROL_RUN_ID}__control_oct_vessels" \
  --oct-tools "$RUN_ROOT/${CONTROL_RUN_ID}__control_oct_tools" \
  --checkpoint "$CHECKPOINT" \
  --torch-hub "$PROJECT_ROOT/weights/torch/hub" \
  --output "$OUTPUT"

if [[ "$BUILD_ONLY" == "1" ]]; then
  echo "Build-only mode: official evaluator skipped"
  exit 0
fi

TEST_ARGUMENTS=(
  --submission "$OUTPUT"
  --data "$PROJECT_ROOT/data/raw"
  --official-repository "$PROJECT_ROOT/external/fido"
  --cases "$CASES"
)
[[ -n "$SCENARIO" ]] && TEST_ARGUMENTS+=(--scenario "$SCENARIO")
python scripts/test_fido_submission.py "${TEST_ARGUMENTS[@]}"
