#!/usr/bin/env bash
# heads0 pooling ablation on one GPU. Effective batch stays 8.
# 5s pool 2 has the same audio tokens as the 10s pool-4 batch-2 run that fit,
# so the microbatch stays 2 and accumulation rises to 4.
# 5s pool 1 is about twice that, so the microbatch drops to 1 and accumulation is 8.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
# shellcheck disable=SC1091
source .venv/bin/activate
export SWIFT_PYTHON="${SWIFT_PYTHON:-$REPO_ROOT/.venv/bin/python}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p output/dac-artifact-warmup-logs
export CUDA_VISIBLE_DEVICES=3
export NPROC_PER_NODE=1
export AUDIO_CROP_SECONDS=5
export AUDIO_EARLY_STOP=0
export AUDIO_PROBE_INTERVAL=250
export ARTIFACT_HEADS=0
export ARTIFACT_CLS_WEIGHT=0
export ARTIFACT_REG_WEIGHT=0
export EFFECTIVE_BATCH=8

run() {
  local pool="$1"
  local micro="$2"
  echo "=== $(date -Is) start heads0 pool=${pool} microbatch=${micro} crop=5 gpu=3 ==="
  env DAC_POOL_SIZE="$pool" PER_DEVICE_BATCH="$micro" \
    OUTPUT_DIR="$REPO_ROOT/output/dac-artifact-warmup-crop5-heads0-pool${pool}" \
    bash scripts/train_projector_warmup.sh \
    --eval_steps 250 \
    --save_steps 500 \
    2>&1 | tee "output/dac-artifact-warmup-logs/crop5-heads0-pool${pool}.log"
  echo "=== $(date -Is) done heads0 pool=${pool} ==="
}

run 2 2
run 1 1
echo "heads0 pool sweep finished"
