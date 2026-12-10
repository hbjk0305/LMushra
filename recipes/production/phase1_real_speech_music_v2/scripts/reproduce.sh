#!/usr/bin/env bash
# Fresh sibling build, keeping the published release and all source populations read-only.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
root="$(cd "$here/../.." && pwd)"
dest="${1:?Usage: bash scripts/reproduce.sh /scratch/tingyup2/projects/AudioLM/production/NEW_DIRECTORY}"
if [[ "$(dirname "$dest")" != "$root/production" || -e "$dest" ]]; then
    echo 'Choose a new sibling directory under the NNN production root.' >&2
    exit 2
fi
mkdir -p "$dest"/{scripts,tests,configs,reports,audit,manifests,views,logs,audio}
cp "$here"/scripts/*.py "$here"/scripts/*.sh "$dest/scripts/"
cp "$here"/tests/*.py "$dest/tests/"
cp "$here"/configs/input_lock.json "$dest/configs/"
source "$root/env.sh"
cd "$dest"
python - <<'PY'
import json,sys
sys.path.insert(0,'scripts')
from shared import digest
for path,expected in json.load(open('configs/input_lock.json')).items():assert digest(path)==expected,path
PY
python scripts/index.py --smoke
(cd "$root/LMushra" && python -m pytest -q tests/test_{audioio,degradations,pipeline,production_runtime,training_export,sampling_v2,mapped_poc}.py) > logs/v1_tests.log
for stage in index eligibility sample groups abx fill_matching captions grounding extension exports diagnostics census panels; do
    /usr/bin/time -f '%e wall_s %U user_s %S sys_s' -o "logs/$stage.time" python -u "scripts/$stage.py" > "logs/$stage.log" 2>&1
done
bash scripts/loader.sh > logs/loader.log 2>&1
python -m pytest -q tests > logs/v2_tests.log
python scripts/reports.py

