#!/usr/bin/env bash
# Build the four-specialist ZIP for the current final pipeline (similarity-only
# tool_only/generic_tool_fallback fit, tuned per-checkpoint thresholds, no
# follow-up refinement) and optionally run the official Task-2 evaluator on it
# locally. Mirrors prepare_and_test_local_submission.sh, pinned to the exact
# four runs used in notebooks/25_modular_mask_provider_pipeline.ipynb and
# scripts/benchmark_final_pipeline.py.
set -Eeuo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RUN_ROOT="${RUN_ROOT:-$PROJECT_ROOT/outputs/remote/training}"
CHECKPOINT="${CHECKPOINT:-best.pt}"
SUBMISSION_NAME="${SUBMISSION_NAME:-final_pipeline_similarity_tool_only}"
CASES="${CASES:-3}"
SCENARIO="${SCENARIO:-}"
BUILD_ONLY="${BUILD_ONLY:-0}"
OUTPUT="$PROJECT_ROOT/outputs/submission/$SUBMISSION_NAME.zip"

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"
echo "==== Building $OUTPUT (loading 4 checkpoints, copying source/weights, zipping)... ===="
python scripts/prepare_four_specialist_submission.py \
  --fundus-vessels "$RUN_ROOT/hierarchy_redesign_01__cf_vessel_ilm_convnext" \
  --fundus-tools "$RUN_ROOT/background_softmax_01__cf_tools_no_ilm_convnext" \
  --oct-vessels "$RUN_ROOT/hierarchy_redesign_01__oct_vessel_ilm_convnext" \
  --oct-tools "$RUN_ROOT/hierarchy_redesign_01__oct_tools_no_ilm_convnext_square512" \
  --fundus-vessels-architecture fundus_high_resolution \
  --fundus-tools-architecture fundus_high_resolution \
  --oct-vessels-architecture oct_high_resolution \
  --oct-tools-architecture oct_high_resolution_tool_extent \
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
echo "==== Running the official evaluator locally on $CASES case(s)... ===="
python scripts/test_fido_submission.py "${TEST_ARGUMENTS[@]}"
