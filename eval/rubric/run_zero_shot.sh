#!/usr/bin/env bash
# Zero-shot check of the rubric prompt (eval/rubric/prompt.py) on the 120 v1 ODAQ pairs,
# before any rubric training: off-the-shelf Qwen2-Audio-7B-Instruct and DAC 30148.
# Waits until the GPU has MIN_FREE_MIB free (enn is shared), then runs both and scores them.
#   source /data/aisaro2/enn_env.sh && bash eval/rubric/run_zero_shot.sh
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
req=eval/rubric/odaq/requests_rubric.enn.jsonl
out=eval/rubric/odaq
min_free=${MIN_FREE_MIB:-30000}
while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "${CUDA_VISIBLE_DEVICES:-0}") < min_free )); do
  sleep 300
done
echo "$(date) GPU free, starting"
[[ -s $out/base-qwen2-audio/predictions.jsonl ]] || \
  bash eval/eval-base-qwen.sh "$req" "$out/base-qwen2-audio/predictions.jsonl"
echo "$(date) base done"
[[ -s $out/dac-30148/predictions.jsonl ]] || \
  OUT_DIR=$out/dac-30148 bash eval/eval-baseline.sh dac "$DAC_RUN/checkpoint-30148" "$req"
echo "$(date) dac done"
"$SWIFT_PYTHON" eval/rubric/score_odaq.py "$out"/{base-qwen2-audio,dac-30148}/predictions.jsonl \
  --summary "$out/zero_shot_summary.csv" | tee "$out/zero_shot_summary.txt"
