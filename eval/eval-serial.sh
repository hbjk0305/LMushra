#!/usr/bin/env bash
set -euo pipefail

# ODAQ inference for a two-stage (serial) checkpoint pair: stage-one projector +
# stage-two LoRA adapter. Runs the same steps as for the single-stage checkpoints:
#   1. descriptions with the standard ODAQ prompt      -> predictions.jsonl
#   2. descriptions with the training (JSON) prompt    -> predictions_native.jsonl
#   3. direct 1-5 severity probabilities               -> severity_direct.jsonl
#   4. follow-up 1-5 severity after the description     -> severity_followup.jsonl
# Usage from the repository root (after `source /data/aisaro2/enn_env.sh`):
#   bash eval/eval-serial.sh ENCODER STAGE1_CHECKPOINT STAGE2_CHECKPOINT [STEP...]
# Example:
#   bash eval/eval-serial.sh dac $SERIAL_DAC_STAGE1/checkpoint-5277 $SERIAL_DAC_STAGE2/checkpoint-2262
# STEPs default to "describe native direct followup". Outputs go to
#   eval/odaq/serial-ENCODER--stage1-N--stage2-M/
# Set OUT_NAME to pick the output folder name (needed when the projector folder
# name has no step suffix, e.g. Tingyu's *-projector folders).
# Request files default to the enn ones; override with REQUESTS, NATIVE_REQUESTS,
# SEVERITY_REQUESTS.

if [[ $# -lt 3 ]]; then
  echo "Usage: bash $0 ENCODER STAGE1_CHECKPOINT STAGE2_CHECKPOINT [describe|native|direct|followup ...]" >&2
  exit 2
fi
encoder=$1
stage1=$(realpath -- "$2")
stage2=$(realpath -- "$3")
shift 3
steps=("$@")
[[ ${#steps[@]} -gt 0 ]] || steps=(describe native direct followup)

[[ -f $stage1/model.safetensors.index.json || -f $stage1/model.safetensors ]] \
  || { echo "Not a stage-one checkpoint (no model safetensors): $stage1" >&2; exit 2; }
[[ -f $stage2/adapter_model.safetensors ]] \
  || { echo "Not a stage-two adapter checkpoint: $stage2" >&2; exit 2; }

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
odaq=$repo_dir/eval/odaq
requests=${REQUESTS:-$odaq/requests.local.enn.jsonl}
native_requests=${NATIVE_REQUESTS:-$odaq/requests_native.enn.jsonl}
severity_requests=${SEVERITY_REQUESTS:-$odaq/severity_direct.enn.jsonl}
out=$odaq/${OUT_NAME:-serial-$encoder--stage1-${stage1##*-}--stage2-${stage2##*-}}
python_bin=${SWIFT_PYTHON:-python}

export LMUSHRA_PROJECTOR_CHECKPOINT=$stage1
mkdir -p -- "$out"
cd -- "$repo_dir"
echo "Projector: $stage1"
echo "Adapter:   $stage2"
echo "Output:    $out"

for step in "${steps[@]}"; do
  echo "[$(date +%H:%M:%S)] $step"
  case "$step" in
    describe)
      OUT_DIR=$out bash eval/eval-baseline.sh "$encoder" "$stage2" "$requests" ;;
    native)
      OUT_DIR=$out DECODE_TAG=native bash eval/eval-baseline.sh "$encoder" "$stage2" "$native_requests" ;;
    direct)
      bash eval/run-severity-probs.sh "$encoder" "$stage2" "$severity_requests" "$out/severity_direct.jsonl" > /dev/null ;;
    followup)
      [[ -f $out/predictions.jsonl ]] || { echo "followup needs $out/predictions.jsonl (run describe first)" >&2; exit 2; }
      "$python_bin" eval/odaq/severity_requests.py "$requests" --followup "$out/predictions.jsonl" \
        -o "$out/severity_followup_requests.jsonl"
      bash eval/run-severity-probs.sh "$encoder" "$stage2" "$out/severity_followup_requests.jsonl" \
        "$out/severity_followup.jsonl" > /dev/null ;;
    *) echo "Unknown step: $step" >&2; exit 2 ;;
  esac
done
echo "[$(date +%H:%M:%S)] done"
