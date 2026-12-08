#!/usr/bin/env bash
# Score one ODAQ run folder that eval-serial.sh (or eval-baseline.sh + run-severity-probs.sh) filled:
#   predictions.jsonl -> analyze, CLAP, listener comparison (word severity, CLAP delta, type named)
#   predictions_<NATIVE>.jsonl -> JSON split, same chain, native fields merged (native_severity / native_score)
#   severity_{direct,followup}.jsonl -> expected severity
# Usage: bash eval/odaq/score_run.sh RUN_DIR [NATIVE_TAG, default native]
set -euo pipefail
d=${1:?run dir}; tag=${2:-native}
py=${SWIFT_PYTHON:-python}
export ODAQ_RATINGS=${ODAQ_RATINGS:-/data/aisaro2/ODAQ/ODAQ_listening_test/ODAQ_results.csv}
chain() {  # predictions.jsonl -> _mushra.csv
  local p=$1
  "$py" eval/odaq/analyze.py "$p" > /dev/null
  "$py" eval/odaq/clap_score.py "$p" > /dev/null 2>&1
  "$py" eval/odaq/compare_mushra.py "${p%.jsonl}.csv" --clap "${p%.jsonl}_clap.csv" > /dev/null
}
chain "$d/predictions.jsonl"
if [[ -f $d/predictions_$tag.jsonl ]]; then
  "$py" eval/odaq/native_json.py split "$d/predictions_$tag.jsonl"
  chain "$d/predictions_${tag}_text.jsonl"
  "$py" eval/odaq/native_json.py merge "$d/predictions_${tag}_text.jsonl" "$d/predictions_${tag}_text_mushra.csv"
fi
for s in direct followup; do
  [[ -f $d/severity_$s.jsonl ]] && "$py" eval/odaq/severity_probs.py "$d/severity_$s.jsonl" --mushra "$d/predictions_mushra.csv" | tail -2
done
echo "scored $d"
