#!/usr/bin/env bash
# Usage: bash scripts/train_calibrated_llm_pretrain.sh baseline|dac|encodec [Swift arguments]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
ENCODER="${1:-}"
case "$ENCODER" in
  baseline) EXTRA=() ;;
  dac|encodec)
    EXTRA=(--external_plugins "$REPO_ROOT/scripts/${ENCODER}_plugin.py"
           --model_type "qwen2_audio_${ENCODER}" --template "qwen2_audio_${ENCODER}"
           --modules_to_save multi_modal_projector) ;;
  *) echo 'Usage: bash scripts/train_calibrated_llm_pretrain.sh baseline|dac|encodec [Swift arguments]' >&2; exit 2 ;;
esac
shift
PYTHON_BIN="${SWIFT_PYTHON:-python}"
DATA_ROOT="/scratch/tingyup2/projects/AudioLM/production/phase1_real_speech_music_v2_curated_half_v1"
DATASET_DIR="${NISQA_DATASET_DIR:-$DATA_ROOT/mixed_dev_v1}"
DATASET_DIR="$(cd "$DATASET_DIR" && pwd)"

# shellcheck source=scripts/audiolm_data_dir.sh
source "$REPO_ROOT/scripts/audiolm_data_dir.sh"
AUDIO_ROOT="${NISQA_AUDIO_ROOT:-/scratch/tingyup2/projects/AudioLM/production/phase1_real_speech_music_v1}"
export PYTHONPATH="${REPO_ROOT}/ms-swift:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/lmushra-numba}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/lmushra-pretrain.XXXXXX")"
trap 'rm -rf -- "$WORK_DIR"' EXIT
FILTERED_DATASET_DIR="$WORK_DIR/filtered"
mkdir "$FILTERED_DATASET_DIR"
if [[ -f "$DATASET_DIR/train.balanced.jsonl" ]]; then
  "$PYTHON_BIN" "$REPO_ROOT/scripts/prepare_mushra_rubric_dataset.py" "$DATASET_DIR" "$WORK_DIR/prepared"
  DATASET_DIR="$WORK_DIR/prepared"
  AUDIO_ROOT="${NISQA_AUDIO_ROOT:-$DATA_ROOT}"
fi
cd "$AUDIO_ROOT"
"$PYTHON_BIN" - "$DATASET_DIR" "$FILTERED_DATASET_DIR" <<'PY'
import json
import sys
from pathlib import Path

source_dir, filtered_dir = map(Path, sys.argv[1:])
for split in ("train", "valid"):
    skipped = 0
    with (source_dir / f"{split}.jsonl").open(encoding="utf-8") as source, (
        filtered_dir / f"{split}.jsonl"
    ).open("w", encoding="utf-8") as filtered:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if any(not Path(audio).is_file() for audio in row["audios"]):
                skipped += 1
                continue
            filtered.write(line)
    print(f"{split}: skipped {skipped:,} samples with missing audio files.", file=sys.stderr)
PY
for split in train valid; do
  if [[ ! -s "$FILTERED_DATASET_DIR/$split.jsonl" ]]; then
    echo "No usable samples in $split.jsonl. Skipping training." >&2
    exit 0
  fi
done
"$PYTHON_BIN" -m swift.cli.main sft \
  --model Qwen/Qwen2-Audio-7B-Instruct --use_hf true \
  "${EXTRA[@]}" \
  --tuner_type lora --torch_dtype bfloat16 \
  --dataset "$FILTERED_DATASET_DIR/train.jsonl" --val_dataset "$FILTERED_DATASET_DIR/valid.jsonl" \
  --split_dataset_ratio 0 --load_from_cache_file false \
  --target_modules all-linear --freeze_llm false --freeze_vit true --freeze_aligner true \
  --lora_rank 32 --lora_alpha 64 --lora_dropout 0.05 \
  --learning_rate 2e-5 --warmup_ratio 0.03 --num_train_epochs 1 \
  --per_device_train_batch_size 16 --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 2 --gradient_checkpointing true \
  --gradient_checkpointing_kwargs '{"use_reentrant":false}' \
  --padding_free false --packing false --max_length 4096 \
  --truncation_strategy delete --strict true \
  --eval_strategy steps --eval_steps 200 --logging_steps 10 \
  --save_steps 200 --save_total_limit 2 \
  --output_dir "$REPO_ROOT/output/calibrated_llm-${ENCODER}" --report_to tensorboard \
  "$@"
