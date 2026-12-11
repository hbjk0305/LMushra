#!/usr/bin/env bash
# First LoRA SFT after projector warmup: frozen ArtifactProjector, caption CE only.
#
#   PROJECTOR_CHECKPOINT=./output/.../multi_modal_projector.pt \
#     bash scripts/train_artifact_lora_sft.sh
#
# Loads the warmup projector (including family/severity heads) into the artifact
# wrapper, freezes the aligner, turns artifact loss off, and trains LoRA on the
# same 24k captions. Do not load that checkpoint into a plain DacProjector.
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

if [[ -z "${PROJECTOR_CHECKPOINT:-}" ]]; then
  echo 'Set PROJECTOR_CHECKPOINT to multi_modal_projector.pt from artifact warmup' >&2
  exit 2
fi
if [[ ! -f "$PROJECTOR_CHECKPOINT" ]]; then
  echo "PROJECTOR_CHECKPOINT not found: $PROJECTOR_CHECKPOINT" >&2
  exit 2
fi
if [[ ! -s "$DATASET_DIR/train.jsonl" || ! -s "$DATASET_DIR/valid.jsonl" ]]; then
  echo "Missing $DATASET_DIR/{train,valid}.jsonl" >&2
  exit 2
fi

export PYTHONPATH="${REPO_ROOT}/ms-swift:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/lmushra-numba}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
export AUDIO_CROP_SECONDS="${AUDIO_CROP_SECONDS:-5}"
export ARTIFACT_HEADS=0
export ARTIFACT_CLS_WEIGHT=0
export ARTIFACT_REG_WEIGHT=0
export PROJECTOR_CHECKPOINT

"$PYTHON_BIN" "$REPO_ROOT/scripts/filter_caption_jsonl.py" \
  --input "$DATASET_DIR" --output "$FILTERED" --audios "$N_AUDIOS"

PER_DEVICE_BATCH="${PER_DEVICE_BATCH:-2}"
EFFECTIVE_BATCH="${EFFECTIVE_BATCH:-8}"
ACCUM=$(( EFFECTIVE_BATCH / (NPROC_PER_NODE * PER_DEVICE_BATCH) ))
if (( ACCUM < 1 )); then ACCUM=1; fi

"$PYTHON_BIN" -m swift.cli.main sft \
  --external_plugins "$REPO_ROOT/scripts/dac_artifact_plugin.py" \
  --model Qwen/Qwen2-Audio-7B-Instruct \
  --model_type qwen2_audio_dac_artifact \
  --template qwen2_audio_dac_artifact \
  --loss_type dac_artifact \
  --use_hf true \
  --tuner_type lora \
  --torch_dtype bfloat16 \
  --dataset "$FILTERED/train.jsonl" \
  --val_dataset "$FILTERED/valid.jsonl" \
  --split_dataset_ratio 0 \
  --load_from_cache_file false \
  --target_modules all-linear \
  --freeze_llm false \
  --freeze_vit true \
  --freeze_aligner true \
  --lora_rank 32 \
  --lora_alpha 64 \
  --lora_dropout 0.05 \
  --learning_rate 2e-5 \
  --warmup_ratio 0.03 \
  --num_train_epochs 1 \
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
  --output_dir "$REPO_ROOT/output/dac-artifact-lora-sft" \
  --report_to tensorboard \
  "$@"
