#!/usr/bin/env bash
set -euo pipefail
v2="$(cd "$(dirname "$0")/.." && pwd)"
root="$(cd "$v2/../.." && pwd)"
source "$root/env.sh"
source "$root/envs/annotation-loader-smoke-v1/bin/activate"
contract="$root/annotations/description-poc-v1/training_contract"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$v2/audit/loader_cache/hf" HF_DATASETS_CACHE="$v2/audit/loader_cache/datasets"
export MODELSCOPE_CACHE="$v2/audit/loader_cache/modelscope" NUMBA_CACHE_DIR="$v2/audit/loader_cache/numba"
export PYTHONPATH="$root/LMushra/src:$contract/ms-swift:$contract"
cd "$v2"
work="$(mktemp -d "$v2/audit/loader_result.XXXXXX")"
python -m deepmushra_annotations.smoke --exports "$v2/audit/loader_fixtures" --production-root "$root/production/phase1_real_speech_music_v1" --training-contract "$contract" --working-directory "$v2" --all-rows --output "$work/receipt.json"
mv "$work/receipt.json" "$v2/audit/loader.json"
rmdir "$work"

python - <<'PY'
import json
from pathlib import Path
import numpy as np
from swift.template.vision_utils import load_audio
items=[json.loads(l) for l in Path('manifests/targeted_audio.jsonl').open()]
results=[]
for split in ('train','valid'):
    samples=[r for r in items if r['artifact']=='gain_change' and r['split']==split][:4]
    for r in samples:
        x,y=(np.array(load_audio(path,sampling_rate=44100),dtype='f8') for path in r['audios'])
        e=float(np.sum((y-x)**2)/np.sum(x*x))
        assert e>0 and np.isclose(e,r['fp32_relative_energy'],rtol=1e-6)
        results.append(dict(id=r['pair_id'],split=split,loader_relative_energy=e))
Path('audit/loader_gain.json').write_text(json.dumps(results,indent=2)+'\n')
PY
