#!/bin/bash
set -eu
w="$(cd "$(dirname "$0")/.." && pwd)"
source "$w/../../env.sh"
source "$w/../../envs/teacher-qwen3-v1/bin/activate"
export CUDA_VISIBLE_DEVICES=0 VLLM_USE_V1=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USAGE_STATS_OPT_OUT=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$w/cache/hf" XDG_CACHE_HOME="$w/cache" XDG_CONFIG_HOME="$w/cache/settings" TMPDIR="/scratch/tingyup2/projects/AudioLM/tmp/curhalf" TORCHINDUCTOR_CACHE_DIR="$w/cache/inductor" TRITON_CACHE_DIR="$w/cache/triton" VLLM_CONFIG_ROOT="$w/cache/vllmconfig"
exec python -u "$w/code/engine.py"

