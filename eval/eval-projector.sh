#!/usr/bin/env bash
set -euo pipefail

# ODAQ inference for a projector-only checkpoint: a bare projector state dict
# (*-dac-projector.pt) on the frozen codec and the frozen base Qwen2-Audio, with no
# LoRA adapter (Jackie's runs, /data/jackiel4/AudioLM/checkpoints on mnn). Steps:
#   describe -> predictions.jsonl, direct -> severity_direct.jsonl,
#   followup -> severity_followup.jsonl (1-5 severity after the description)
# Usage from the repository root (after `source /data/aisaro2/enn_env.sh`):
#   bash eval/eval-projector.sh ENCODER PROJECTOR_PT [STEP...]
# Example:
#   bash eval/eval-projector.sh dac $JACKIE_CKPTS/heads0-step6000-dac-projector.pt
# Output: eval/odaq/projector-ENCODER--NAME/ (NAME = file name minus -ENCODER-projector.pt)

if [[ $# -lt 2 ]]; then
  echo "Usage: bash $0 ENCODER PROJECTOR_PT [describe|direct|followup ...]" >&2
  exit 2
fi
encoder=$1
projector=$(realpath -- "$2")
shift 2
steps=("$@")
[[ ${#steps[@]} -gt 0 ]] || steps=(describe direct followup)
[[ -f $projector ]] || { echo "Missing projector file: $projector" >&2; exit 2; }

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
odaq=$repo_dir/eval/odaq
requests=${REQUESTS:-$odaq/requests.local.enn.jsonl}
severity_requests=${SEVERITY_REQUESTS:-$odaq/severity_direct.enn.jsonl}
name=$(basename -- "$projector" .pt); name=${name%-"$encoder"-projector}
out=$odaq/projector-$encoder--$name
python_bin=${SWIFT_PYTHON:-python}

export LMUSHRA_PROJECTOR_CHECKPOINT=$projector
mkdir -p -- "$out"
cd -- "$repo_dir"
echo "Projector: $projector (no adapter)"
echo "Output:    $out"

for step in "${steps[@]}"; do
  echo "[$(date +%H:%M:%S)] $step"
  case "$step" in
    describe)
      OUT_DIR=$out bash eval/eval-baseline.sh "$encoder" none "$requests" ;;
    direct)
      bash eval/run-severity-probs.sh "$encoder" none "$severity_requests" "$out/severity_direct.jsonl" > /dev/null ;;
    followup)
      [[ -f $out/predictions.jsonl ]] || { echo "followup needs $out/predictions.jsonl (run describe first)" >&2; exit 2; }
      "$python_bin" eval/odaq/severity_requests.py "$requests" --followup "$out/predictions.jsonl" \
        -o "$out/severity_followup_requests.jsonl"
      bash eval/run-severity-probs.sh "$encoder" none "$out/severity_followup_requests.jsonl" \
        "$out/severity_followup.jsonl" > /dev/null ;;
    *) echo "Unknown step: $step" >&2; exit 2 ;;
  esac
done
echo "[$(date +%H:%M:%S)] done"
