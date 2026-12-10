#!/bin/bash
set -eu
source /data/tingyup2/projects/AudioLM/env.sh
cd /data/tingyup2/projects/AudioLM/audit_notes/corrective-captions-20261208
B=/data/tingyup2/projects/AudioLM/caption-poc-fast-v3
source "$B/env-v1/bin/activate"
export CUDA_VISIBLE_DEVICES=0,1 VLLM_USE_V1=1 VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DO_NOT_TRACK=1 VLLM_USAGE_STATS_OPT_OUT=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export LIBRARY_PATH="$B/lib" LD_LIBRARY_PATH="$B/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" XDG_CACHE_HOME="$PWD/work/cache" VLLM_CACHE_ROOT="$PWD/work/cache/vllm" PYTHONDONTWRITEBYTECODE=1
exec python -u code/engine.py >work/log 2>&1
