#!/usr/bin/env bash
# Train LMushra (DAC) on a rubric-JSON rung: LM loss only, 1 epoch, starting from the DAC 30148
# projector (bare .pt, loaded by the DAC plugin via LMUSHRA_PROJECTOR_CHECKPOINT) and a fresh LoRA.
# The projector keeps training (modules_to_save), as in the DAC 30148 run.
#   source /data/aisaro2/mnn_env.sh
#   bash eval/rubric/train_rubric.sh R1 [extra swift sft args]
#   SMOKE=1 bash eval/rubric/train_rubric.sh R1        # 200-step smoke run (LMR-5)
# Env: CUDA_VISIBLE_DEVICES (default 0,2; jb82 uses 1 and 3), BATCH (per device, default 4; 8 OOMs on an L40S), GRAD_ACC (default 6),
#      OUT_ROOT (default $LMUSHRA_DATA/runs), PROJECTOR (default $CKPTS/dac30148-projector.pt).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"
RUNG="${1:?usage: train_rubric.sh <rung, e.g. R1> [swift args]}"
shift
: "${RUNGS:?source /data/aisaro2/mnn_env.sh first}"
train="$RUNGS/$RUNG.jsonl"
valid="$RUNGS/${VALID:-valid480}.jsonl"
for f in "$train" "$valid"; do [[ -s $f ]] || { echo "missing $f" >&2; exit 2; }; done

export LMUSHRA_PROJECTOR_CHECKPOINT="${PROJECTOR:-$CKPTS/dac30148-projector.pt}"
[[ -s $LMUSHRA_PROJECTOR_CHECKPOINT ]] || { echo "missing $LMUSHRA_PROJECTOR_CHECKPOINT" >&2; exit 2; }
export PYTHONPATH="${REPO_ROOT}/ms-swift:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,2}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-$(awk -F, '{print NF}' <<<"$CUDA_VISIBLE_DEVICES")}"
# mnn is shared: torchrun's default port 29500 may be taken by another user's job.
export MASTER_PORT="${MASTER_PORT:-$("$SWIFT_PYTHON" -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')}"

name="rubric-dac-$RUNG"
steps=(--num_train_epochs 1 --eval_steps 250 --save_steps 250 --save_total_limit 3)
if [[ ${SMOKE:-0} == 1 ]]; then
  name="$name-smoke"
  steps=(--max_steps 200 --eval_steps 100 --save_steps 200 --save_total_limit 1)
fi
out="${OUT_ROOT:-$LMUSHRA_DATA/runs}/$name"
mkdir -p "$out"

"$SWIFT_PYTHON" -m swift.cli.main sft \
  --model Qwen/Qwen2-Audio-7B-Instruct --use_hf true \
  --external_plugins "$REPO_ROOT/scripts/dac_plugin.py" \
  --model_type qwen2_audio_dac --template qwen2_audio_dac \
  --modules_to_save multi_modal_projector \
  --tuner_type lora --torch_dtype bfloat16 \
  --dataset "$train" --val_dataset "$valid" \
  --split_dataset_ratio 0 --load_from_cache_file false \
  --target_modules all-linear --freeze_llm false --freeze_vit true --freeze_aligner true \
  --lora_rank 32 --lora_alpha 64 --lora_dropout 0.05 \
  --learning_rate 2e-5 --warmup_ratio 0.03 \
  --per_device_train_batch_size "${BATCH:-4}" --per_device_eval_batch_size 4 \
  --gradient_accumulation_steps "${GRAD_ACC:-6}" --gradient_checkpointing true \
  --gradient_checkpointing_kwargs '{"use_reentrant":false}' \
  --padding_free false --packing false --max_length 4096 \
  --truncation_strategy delete --strict true \
  --dataloader_num_workers 8 \
  --eval_strategy steps --logging_steps 10 "${steps[@]}" \
  --output_dir "$out" --report_to tensorboard \
  "$@" 2>&1 | tee -a "$out/train.log"
