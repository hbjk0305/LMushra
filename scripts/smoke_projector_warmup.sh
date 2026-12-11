#!/usr/bin/env bash
# Two-step smoke for AudioLM artifact projector warmup on GPUs 2,3.
#
# Uses the real 24k settings: artifact model/loss, 5s crop, per-device batch 2,
# grad-accum 2. On OOM, retry with PER_DEVICE_BATCH=1 ACCUM via EFFECTIVE_BATCH,
# or shorten AUDIO_CROP_SECONDS toward 3.
#
#   bash scripts/smoke_projector_warmup.sh
#   PER_DEVICE_BATCH=1 bash scripts/smoke_projector_warmup.sh
#   AUDIO_CROP_SECONDS=3 bash scripts/smoke_projector_warmup.sh
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
PYTHON_BIN="${SWIFT_PYTHON:-$REPO_ROOT/.venv/bin/python}"
export SWIFT_PYTHON="$PYTHON_BIN"

# shellcheck source=scripts/audiolm_data_dir.sh
source "$REPO_ROOT/scripts/audiolm_data_dir.sh"

DATASET_DIR="${AUDIOLM_WARMUP_DIR:-$AUDIOLM_DATA_DIR/projector-warmup-24k}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
export AUDIO_PROBE_INTERVAL=2
export AUDIO_PROBE_EXAMPLES=2
export PROJECTOR_ZERO_INIT_LAST=1
export AUDIO_CROP_SECONDS="${AUDIO_CROP_SECONDS:-5}"
export ARTIFACT_HEADS="${ARTIFACT_HEADS:-1}"
export ARTIFACT_CLS_WEIGHT="${ARTIFACT_CLS_WEIGHT:-1}"
export ARTIFACT_REG_WEIGHT="${ARTIFACT_REG_WEIGHT:-0.5}"
export PER_DEVICE_BATCH="${PER_DEVICE_BATCH:-2}"
export EFFECTIVE_BATCH="${EFFECTIVE_BATCH:-8}"
export CAPTION_TASK=ab

SMOKE_ROOT="$REPO_ROOT/output/dac-artifact-projector-warmup-smoke"
DATA_DIR="$SMOKE_ROOT/data"
RUN_DIR="$SMOKE_ROOT/run"
LOG="$SMOKE_ROOT/smoke.log"
mkdir -p "$DATA_DIR" "$RUN_DIR"
rm -rf "$RUN_DIR"
mkdir -p "$RUN_DIR"

if [[ ! -s "$DATASET_DIR/train.jsonl" || ! -s "$DATASET_DIR/valid.jsonl" ]]; then
  echo "Missing $DATASET_DIR/{train,valid}.jsonl" >&2
  exit 2
fi

"$PYTHON_BIN" - <<PY
import json
from pathlib import Path
src = Path("$DATASET_DIR")
dst = Path("$DATA_DIR")
dst.mkdir(parents=True, exist_ok=True)
def take(name, n):
    rows = []
    for line in (src / name).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if len(row.get("audios") or []) != 2:
            continue
        if "degradation" not in (row.get("chat_template_kwargs") or {}):
            continue
        rows.append(row)
        if len(rows) == n:
            break
    if len(rows) < n:
        raise SystemExit(f"needed {n} two-audio rows in {name}, found {len(rows)}")
    (dst / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
take("train.jsonl", 4)
take("valid.jsonl", 2)
print(f"smoke data: {dst}")
PY

set -o pipefail
AUDIOLM_WARMUP_DIR="$DATA_DIR" \
  bash "$REPO_ROOT/scripts/train_projector_warmup.sh" \
  --max_steps 2 \
  --eval_steps 2 \
  --save_steps 2 \
  --logging_steps 1 \
  --save_total_limit 1 \
  --add_version false \
  --output_dir "$RUN_DIR" \
  2>&1 | tee "$LOG"

"$PYTHON_BIN" - <<PY
import ast
import re
import torch
from pathlib import Path
log = Path("$LOG").read_text(errors="replace")
run = Path("$RUN_DIR")
if "freeze_parameters:" not in log or "language_model" not in log or "audio_tower" not in log:
    raise SystemExit("smoke failed: LLM/codec were not frozen")
match = re.search(r"Trainable parameters \((\d+)\): (\[.*?\])", log)
if not match:
    raise SystemExit("smoke failed: trainable-parameter report missing")
names = ast.literal_eval(match.group(2))
if not names or any("multi_modal_projector" not in name for name in names):
    raise SystemExit(f"smoke failed: unexpected trainable parameters: {names}")
if "'loss'" not in log and '"loss"' not in log and "loss" not in log:
    raise SystemExit("smoke failed: no loss logged")
weights = list(run.rglob("multi_modal_projector.pt"))
if not weights:
    raise SystemExit(f"smoke failed: no projector checkpoint under {run}")
state = torch.load(weights[0], map_location="cpu", weights_only=True)
# ArtifactProjector nests the language MLP under language_projector.
last = state.get("language_projector.3.weight")
if last is None or not last.abs().sum():
    raise SystemExit("smoke failed: projector final layer did not train")
if "family_head.weight" not in state or "severity_head.weight" not in state:
    raise SystemExit("smoke failed: artifact heads missing from checkpoint")
print(f"smoke ok: trainable={len(names)} projector={weights[0]} "
      f"crop='$AUDIO_CROP_SECONDS' batch='$PER_DEVICE_BATCH'")
PY
