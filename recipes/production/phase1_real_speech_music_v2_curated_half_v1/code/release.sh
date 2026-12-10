#!/usr/bin/env bash
set -euo pipefail
w="$(cd "$(dirname "$0")/.." && pwd)"
cd "$w"
source ../../env.sh
export PYTHONDONTWRITEBYTECODE=1
python -c "import json; assert json.load(open('reports/qualification.json'))['passed']"
python -c "import json; assert all(json.load(open('reports/'+k+'.json'))['passed'] for k in ('fresh_gate','blind_gate'))"
if [[ "${1:-}" == "--resume-export" ]]; then
 python -c "import sqlite3,json; c=sqlite3.connect('file:work/build.sqlite?mode=ro',uri=True); assert dict(c.execute('select a,count(*) from selected join candidates using(id) group by a'))==dict.fromkeys(('LP','SH','UN','QN'),105786); assert not any(json.load(open('reports/selection.json'))['shortfalls'].values())"
else
 python -u code/population.py
fi
python -u code/deliver.py
python -u code/verify.py
source ../../envs/annotation-loader-smoke-v1/bin/activate
contract="$w/../../annotations/description-poc-v1/training_contract"
export PYTHONPATH="$w/../../LMushra/src:$contract/ms-swift:$contract" CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$w/cache/loader_hf" HF_DATASETS_CACHE="$w/cache/datasets" MODELSCOPE_CACHE="$w/cache/modelscope" NUMBA_CACHE_DIR="$w/cache/numba" XDG_CACHE_HOME="$w/cache"
python -u code/verify.py --loader
python -u code/seal.py

