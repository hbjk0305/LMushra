#!/usr/bin/env bash
# 5-second pool-size ablation: pools 4, 2, 1 for caption-only and cls=1, reg=1.
# Early stop is off. Validation and probes run every 250 steps.
#
#   bash scripts/run_pool_ablation.sh
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
# shellcheck disable=SC1091
source .venv/bin/activate
export SWIFT_PYTHON="${SWIFT_PYTHON:-$REPO_ROOT/.venv/bin/python}"
mkdir -p output/dac-artifact-warmup-logs
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
export PER_DEVICE_BATCH="${PER_DEVICE_BATCH:-2}"
export AUDIO_CROP_SECONDS=5
export AUDIO_EARLY_STOP=0
export AUDIO_PROBE_INTERVAL=250
export AUDIO_PROBE_EXAMPLES="${AUDIO_PROBE_EXAMPLES:-100}"

run() {
  local name="$1"
  local pool="$2"
  shift 2
  echo "=== $(date -Is) start ${name} pool=${pool} crop=5 ==="
  env AUDIO_CROP_SECONDS=5 DAC_POOL_SIZE="$pool" AUDIO_EARLY_STOP=0 AUDIO_PROBE_INTERVAL=250 \
    SWIFT_PYTHON="$SWIFT_PYTHON" "$@" \
    OUTPUT_DIR="$REPO_ROOT/output/dac-artifact-warmup-crop5-${name}-pool${pool}" \
    bash scripts/train_projector_warmup.sh \
    --eval_steps 250 \
    --save_steps 500 \
    2>&1 | tee "output/dac-artifact-warmup-logs/crop5-${name}-pool${pool}.log"
  echo "=== $(date -Is) done ${name} pool=${pool} ==="
}

# Safer pools first so a pool-1 OOM does not skip the matched 4-vs-2 comparison.
run heads0 4 ARTIFACT_HEADS=0 ARTIFACT_CLS_WEIGHT=0 ARTIFACT_REG_WEIGHT=0
run cls1-reg1 4 ARTIFACT_CLS_WEIGHT=1 ARTIFACT_REG_WEIGHT=1
run heads0 2 ARTIFACT_HEADS=0 ARTIFACT_CLS_WEIGHT=0 ARTIFACT_REG_WEIGHT=0
run cls1-reg1 2 ARTIFACT_CLS_WEIGHT=1 ARTIFACT_REG_WEIGHT=1
run heads0 1 ARTIFACT_HEADS=0 ARTIFACT_CLS_WEIGHT=0 ARTIFACT_REG_WEIGHT=0
run cls1-reg1 1 ARTIFACT_CLS_WEIGHT=1 ARTIFACT_REG_WEIGHT=1
echo "pool sweep finished"
