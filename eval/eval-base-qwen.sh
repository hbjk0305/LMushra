#!/usr/bin/env bash
set -euo pipefail

# Off-the-shelf Qwen2-Audio-7B-Instruct (its own Whisper audio encoder, no DAC/EnCodec
# plugin, no projector or LoRA from our training) on the same ODAQ requests.
# Usage from the repository root:
#   bash eval/eval-base-qwen.sh REQUESTS_JSONL OUT_JSONL [describe|severity]
# describe (default): greedy descriptions, as eval-baseline.sh.
# severity: one token with top-50 log-probabilities, as run-severity-probs.sh.

[[ $# -ge 2 && -f $1 ]] || { echo "Usage: bash $0 REQUESTS_JSONL OUT_JSONL [describe|severity]" >&2; exit 2; }
# ADAPTERS=<checkpoint dir> adds a LoRA trained on the stock encoder (e.g. the
# calibrated_llm_sev-baseline run); unset, it is the off-the-shelf model.
requests=$(realpath -- "$1") out=$2 mode=${3:-describe}
adapter_args=()
if [[ -n ${ADAPTERS:-} ]]; then
  [[ -d $ADAPTERS ]] || { echo "Missing adapter directory: $ADAPTERS" >&2; exit 2; }
  adapter_args=(--adapters "$(realpath -- "$ADAPTERS")")
fi
case "$mode" in
  describe) gen=(--max_new_tokens 160) ;;
  severity) gen=(--max_new_tokens 1 --logprobs true --top_logprobs 50) ;;
  *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="$repo_dir/ms-swift:$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
export NUMBA_CACHE_DIR=${NUMBA_CACHE_DIR:-/tmp/lmushra-numba}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
mkdir -p -- "$(dirname -- "$out")"

"${SWIFT_PYTHON:-python}" -m swift.cli.main infer \
  --model Qwen/Qwen2-Audio-7B-Instruct \
  "${adapter_args[@]}" \
  --use_hf true \
  --infer_backend transformers \
  --val_dataset "$requests" \
  --result_path "$out" \
  --max_batch_size 1 \
  --temperature 0 \
  --stream false \
  --load_from_cache_file false \
  "${gen[@]}" \
  > "${out%.jsonl}.log" 2>&1
