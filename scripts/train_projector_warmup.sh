#!/usr/bin/env bash
# Stage 1 projector-only warmup on the AudioLM 24k reference/degraded set.
#
#   bash scripts/train_projector_warmup.sh
#   ARTIFACT_HEADS=0 bash scripts/train_projector_warmup.sh   # caption-only ablation
#   ARTIFACT_CLS_WEIGHT=1 ARTIFACT_REG_WEIGHT=0.5 bash scripts/train_projector_warmup.sh
#
# Defaults: GPUs 2,3; 5s crop; artifact model+loss; ARTIFACT_HEADS on; batch 2;
# grad-accum 2 (effective batch 8); 2 epochs (~3000 steps/epoch on 24k); LR 5e-4.
# Set ARTIFACT_HEADS=0 to keep the same wrapper but drop family/severity loss.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

# shellcheck source=scripts/audiolm_data_dir.sh
source "$REPO_ROOT/scripts/audiolm_data_dir.sh"

DATASET_DIR="${AUDIOLM_WARMUP_DIR:-$AUDIOLM_DATA_DIR/projector-warmup-24k}"
TASK="${CAPTION_TASK:-ab}"
case "$TASK" in
  mos) N_AUDIOS=1 ;;
  ab) N_AUDIOS=2 ;;
  *) echo 'CAPTION_TASK must be mos or ab' >&2; exit 2 ;;
esac
FILTERED="$DATASET_DIR/$TASK"
PYTHON_BIN="${SWIFT_PYTHON:-python}"
export PYTHONPATH="${REPO_ROOT}/ms-swift:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/lmushra-numba}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
export PROJECTOR_ZERO_INIT_LAST="${PROJECTOR_ZERO_INIT_LAST:-1}"
export AUDIO_PROBE_INTERVAL="${AUDIO_PROBE_INTERVAL:-500}"
export AUDIO_PROBE_EXAMPLES="${AUDIO_PROBE_EXAMPLES:-100}"
export AUDIO_CROP_SECONDS="${AUDIO_CROP_SECONDS:-5}"
export DAC_POOL_SIZE="${DAC_POOL_SIZE:-4}"
export ARTIFACT_HEADS="${ARTIFACT_HEADS:-1}"
export ARTIFACT_CLS_WEIGHT="${ARTIFACT_CLS_WEIGHT:-1}"
export ARTIFACT_REG_WEIGHT="${ARTIFACT_REG_WEIGHT:-0.5}"

if [[ ! -s "$DATASET_DIR/train.jsonl" || ! -s "$DATASET_DIR/valid.jsonl" ]]; then
  echo "Missing $DATASET_DIR/{train,valid}.jsonl" >&2
  exit 2
fi

"$PYTHON_BIN" "$REPO_ROOT/scripts/filter_caption_jsonl.py" \
  --input "$DATASET_DIR" --output "$FILTERED" --audios "$N_AUDIOS"

PER_DEVICE_BATCH="${PER_DEVICE_BATCH:-2}"
EFFECTIVE_BATCH="${EFFECTIVE_BATCH:-8}"
ACCUM=$(( EFFECTIVE_BATCH / (NPROC_PER_NODE * PER_DEVICE_BATCH) ))
if (( ACCUM < 1 )); then ACCUM=1; fi
TRAIN_ROWS="$("$PYTHON_BIN" -c "print(sum(1 for line in open('$FILTERED/train.jsonl') if line.strip()))")"
STEPS_PER_EPOCH=$(( (TRAIN_ROWS + EFFECTIVE_BATCH - 1) / EFFECTIVE_BATCH ))
NUM_EPOCHS="${NUM_TRAIN_EPOCHS:-2}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/output/dac-artifact-projector-warmup}"
echo "warmup schedule: train_rows=${TRAIN_ROWS} effective_batch=${EFFECTIVE_BATCH} (per_device=${PER_DEVICE_BATCH} nproc=${NPROC_PER_NODE} accum=${ACCUM}) steps_per_epoch=${STEPS_PER_EPOCH} num_train_epochs=${NUM_EPOCHS} crop=${AUDIO_CROP_SECONDS}s pool=${DAC_POOL_SIZE}"

# Caption-only ablation skips the head forward, so DDP needs unused-parameter mode.
# Swift's freeze_aligner=false also re-enables head weights after the loader freezes them.
DDP_ARGS=()
case "${ARTIFACT_HEADS}" in
  0|false|False|off|OFF|no|NO) DDP_ARGS+=(--ddp_find_unused_parameters true) ;;
esac

"$PYTHON_BIN" -m swift.cli.main sft \
  --external_plugins "$REPO_ROOT/scripts/dac_artifact_plugin.py" "$REPO_ROOT/scripts/audio_use_probe.py" \
  --model Qwen/Qwen2-Audio-7B-Instruct \
  --model_type qwen2_audio_dac_artifact \
  --template qwen2_audio_dac_artifact \
  --loss_type dac_artifact \
  --use_hf true \
  --tuner_type full \
  --torch_dtype bfloat16 \
  --dataset "$FILTERED/train.jsonl" \
  --val_dataset "$FILTERED/valid.jsonl" \
  --split_dataset_ratio 0 \
  --load_from_cache_file false \
  --freeze_llm true \
  --freeze_vit true \
  --freeze_aligner false \
  --learning_rate 5e-4 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.03 \
  --num_train_epochs "$NUM_EPOCHS" \
  --per_device_train_batch_size "$PER_DEVICE_BATCH" \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps "$ACCUM" \
  --gradient_checkpointing true \
  --gradient_checkpointing_kwargs '{"use_reentrant":false}' \
  --padding_free false \
  --packing false \
  --max_length 4096 \
  --truncation_strategy delete \
  --strict true \
  --eval_strategy steps \
  --eval_steps 500 \
  --logging_steps 10 \
  --save_steps 500 \
  --save_total_limit 2 \
  --save_only_model true \
  --callbacks audio_use_probe \
  --output_dir "$OUTPUT_DIR" \
  --report_to tensorboard \
  "${DDP_ARGS[@]}" \
  "$@"
