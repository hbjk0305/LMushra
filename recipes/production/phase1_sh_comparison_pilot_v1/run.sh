#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=/scratch/tingyup2/projects/AudioLM
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="/scratch/tingyup2/tmp/shpilotv1" HF_HOME="$PWD/work/cache/hf" XDG_CACHE_HOME="$PWD/work/cache" HF_DATASETS_CACHE="$PWD/work/cache/datasets" NUMBA_CACHE_DIR="$PWD/work/cache/numba" MODELSCOPE_CACHE="$PWD/work/cache/modelscope" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR" "$HF_HOME" "$XDG_CACHE_HOME" "$HF_DATASETS_CACHE" "$NUMBA_CACHE_DIR" "$MODELSCOPE_CACHE"
export PYTHONPATH="$root/LMushra/src:$root/annotations/description-poc-v1/training_contract/ms-swift:$root/annotations/description-poc-v1/training_contract"
case "$1" in
  choose|render|export|match_controls|check|score|selftest) py="$root/envs/production-py310/bin/python" ;;
  semantic|loader) py="$root/envs/annotation-loader-smoke-v1/bin/python" ;;
  *) exit 2 ;;
esac
stage="$1"
shift
exec "$py" "code/$stage.py" "$@"
