#!/usr/bin/env bash
# Train the four specialist segmentation models of the submitted pipeline
# (production_ensemble_01): CF vessels+ILM, CF tools, OCT vessels+ILM, OCT tools,
# each once per split. A split is a random 90/10 frame split with its own seed.
# The v1 submission ensembles splits 0-2; the v2 benchmark uses all five.
#
#   scripts/train_production_ensemble.sh                 # all 4 models x 5 splits
#   SPLITS="0" MODELS="cf_vessel_ilm" scripts/train_production_ensemble.sh
#
# Expects the mask cache from scripts/prepare_semantic_mask_cache.py and, for
# ImageNet-pretrained encoders, the ConvNeXt weights from
# scripts/prepare_convnext_weights.sh. Extra arguments are passed to every run
# (e.g. --device cpu --workers 0).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
RAW="${RAW:-data/raw}"
MASKS="${MASKS:-data/processed/semantic_masks_v1}"
OUTPUT="${OUTPUT:-outputs/training}"
RUN_ID="${RUN_ID:-production_ensemble_01}"
EPOCHS="${EPOCHS:-80}"
SPLITS="${SPLITS:-0 1 2 3 4}"
MODELS="${MODELS:-cf_vessel_ilm cf_tools_no_ilm oct_vessel_ilm oct_tools_no_ilm}"
export TORCH_HOME="${TORCH_HOME:-$ROOT/weights/torch}"

# shared by all four models
COMMON=(
  --raw "$RAW" --split-mode fraction --validation-fraction 0.1
  --epochs "$EPOCHS" --early-stopping-patience 80
  --optimizer adamw --scheduler cosine --warmup-epochs 5
  --encoder-learning-rate 3e-4 --head-learning-rate 3e-4 --weight-decay 1e-4
  --maximum-sampling-weight 5 --photometric-identity-probability 0.15
  # recorded in run.json only; the fraction split ignores them
  --validation-scenarios Scenario_09 --test-scenarios Scenario_10
)

for split in $SPLITS; do
  seed=$((17 + 12 * split))  # 17, 29, 41, 53, 65
  for model in $MODELS; do
    out="$OUTPUT/${RUN_ID}__${model}_convnext__split${split}"
    echo "== $model split $split (seed $seed) -> $out"
    case "$model" in
      cf_vessel_ilm)
        "$PYTHON" "$ROOT/scripts/train_fundus_segmentation.py" "${COMMON[@]}" \
          --mask-cache "$MASKS/fundus_masks.npz" --output "$out" --seed "$seed" \
          --class-weights 1 1 1 1 1 --scheduler-patience 6 \
          --segmentation-task vessel_ilm --model-variant high_resolution \
          --loss-profile control --vessel-cldice-weight 0.1 \
          --spatial-strategy sliding --sampling-regime weighted \
          --augmentation-profile hard_v2 "$@" ;;
      cf_tools_no_ilm)
        "$PYTHON" "$ROOT/scripts/train_fundus_segmentation.py" "${COMMON[@]}" \
          --mask-cache "$MASKS/fundus_masks.npz" --output "$out" --seed "$seed" \
          --class-weights 1 1 1 1 1 --scheduler-patience 6 \
          --segmentation-task tools_no_ilm --model-variant high_resolution_tool_extent \
          --loss-profile tool_extent --vessel-cldice-weight 0 \
          --spatial-strategy full --sampling-regime weighted \
          --augmentation-profile hard_v2 "$@" ;;
      oct_vessel_ilm)
        "$PYTHON" "$ROOT/scripts/train_segmentation.py" oct_native_enface "${COMMON[@]}" \
          --oct-mask-cache "$MASKS/oct_masks.npz" --output "$out" --seed "$seed" \
          --scheduler-patience 4 \
          --segmentation-task vessel_ilm --enface-model-variant high_resolution \
          --loss-profile control --vessel-cldice-weight 0.1 \
          --projection-preset mean_std_max --augmentation-shape 128 512 "$@" ;;
      oct_tools_no_ilm)
        "$PYTHON" "$ROOT/scripts/train_segmentation.py" oct_native_enface "${COMMON[@]}" \
          --oct-mask-cache "$MASKS/oct_masks.npz" --output "$out" --seed "$seed" \
          --scheduler-patience 4 \
          --segmentation-task tools_no_ilm --enface-model-variant high_resolution_tool_extent \
          --loss-profile tool_extent --vessel-cldice-weight 0.1 \
          --projection-preset mean_std_max --augmentation-shape 128 512 "$@" ;;
      *) echo "unknown model: $model" >&2; exit 1 ;;
    esac
  done
done
