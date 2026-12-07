#!/usr/bin/env bash
set -euo pipefail

# Usage from the repository root:
#   bash eval/eval-baseline.sh ENCODER CHECKPOINT_DIR REQUESTS_JSONL
# Example:
#   bash eval/eval-baseline.sh dac \
#     output/phase1_real_speech_music_v1-dac/v2-20261115-153620/checkpoint-6400 \
#     eval/odaq/requests.jsonl
# Supported encoders: dac, encodec.
# Outputs go next to REQUESTS_JSONL in TRAINING_DIR--RUN_DIR--CHECKPOINT_DIR
# unless OUT_DIR is set.
# Override the default GPU (0) or Python interpreter with CUDA_VISIBLE_DEVICES
# or SWIFT_PYTHON.
# Decoding defaults to greedy. Extra arguments go to swift infer and override it;
# set DECODE_TAG to write predictions_TAG.jsonl / inference_TAG.log instead, e.g.
#   DECODE_TAG=beam4 bash eval/eval-baseline.sh dac CKPT REQUESTS --num_beams 4

usage() {
  echo "Usage: [DECODE_TAG=name] bash $0 ENCODER CHECKPOINT_DIR REQUESTS_JSONL [swift infer arguments]"
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  usage
  exit 0
fi
if [[ $# -lt 3 ]]; then
  usage >&2
  exit 2
fi
encoder=$1
case "$encoder" in
  dac|encodec) ;;
  *)
    echo "Unsupported encoder: $encoder (expected dac or encodec)" >&2
    exit 2
    ;;
esac
# CHECKPOINT_DIR=none runs the base LLM without a LoRA adapter (projector-only
# runs; set LMUSHRA_PROJECTOR_CHECKPOINT and OUT_DIR).
if [[ $2 == none ]]; then
  [[ -n ${OUT_DIR:-} && -f "$3" ]] || { echo "CHECKPOINT_DIR=none needs OUT_DIR and an existing request file" >&2; exit 2; }
elif [[ ! -d "$2" || ! -f "$3" ]]; then
  echo "Expected an existing checkpoint directory and request file: $2 $3" >&2
  exit 2
fi

if [[ $2 == none ]]; then
  checkpoint=none adapter_args=()
else
  checkpoint=$(realpath -- "$2") adapter_args=(--adapters "$checkpoint")
fi
requests=$(realpath -- "$3")
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
run_dir=$(dirname -- "$checkpoint")
training_name=$(basename -- "$(dirname -- "$run_dir")")
out=${OUT_DIR:-$(dirname -- "$requests")/"$training_name--$(basename -- "$run_dir")--$(basename -- "$checkpoint")"}
shift 3
suffix=${DECODE_TAG:+_$DECODE_TAG}

python_bin=${SWIFT_PYTHON:-/home/hwangbo5/miniconda3/envs/swift/bin/python}
export PATH="$(dirname -- "$python_bin"):$PATH"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTHONPATH="$repo_dir/ms-swift:$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
export NUMBA_CACHE_DIR=${NUMBA_CACHE_DIR:-/tmp/lmushra-numba}

mkdir -p -- "$out"
cd -- "$repo_dir"
echo "Writing evaluation results to $out"
"$python_bin" -m swift.cli.main infer \
  --model Qwen/Qwen2-Audio-7B-Instruct \
  "${adapter_args[@]}" \
  --use_hf true \
  --infer_backend transformers \
  --val_dataset "$requests" \
  --result_path "$out/predictions$suffix.jsonl" \
  --max_batch_size 1 \
  --max_new_tokens 160 \
  --temperature 0 \
  --stream false \
  --load_from_cache_file false \
  --external_plugins "$repo_dir/scripts/${encoder}_plugin.py" \
  --model_type "qwen2_audio_$encoder" \
  --template "qwen2_audio_$encoder" \
  "$@" \
  > "$out/inference$suffix.log" 2>&1
