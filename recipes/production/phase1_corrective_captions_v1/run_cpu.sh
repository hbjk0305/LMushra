#!/usr/bin/env bash
set -eu
root=/scratch/tingyup2/projects/AudioLM
source "$root/env.sh"
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export XDG_CACHE_HOME="$PWD/work/cache" HF_DATASETS_CACHE="$PWD/work/cache/datasets" HF_HOME="$PWD/work/cache/hf" NUMBA_CACHE_DIR="$PWD/work/cache/numba" MODELSCOPE_CACHE="$PWD/work/cache/modelscope"
stage="$1"
shift
case "$stage" in
  select) exec python3 code/select_pool.py ;;
  evidence|extend|check_tail) exec "$root/envs/production-py310/bin/python" "code/$stage.py" ;;
  author) exec python3 code/captions.py write ;;
  reviewer) exec python3 code/captions.py review ;;
  controls) exec python3 code/challenge.py ;;
  publish|neighbors) exec "$root/envs/annotation-loader-smoke-v1/bin/python" "code/$stage.py" "$@" ;;
  verify) exec "$root/envs/production-py310/bin/python" code/verify.py ;;
  loader)
    contract="$root/annotations/description-poc-v1/training_contract"
    export PYTHONPATH="$root/LMushra/src:$contract/ms-swift:$contract"
    exec "$root/envs/annotation-loader-smoke-v1/bin/python" code/verify.py --loader ;;
  report) exec python3 code/report.py ;;
  *) exit 2 ;;
esac
