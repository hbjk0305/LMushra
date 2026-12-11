from pathlib import Path
import json,hashlib,os
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parents[1]
PARENT=ROOT.parent/'phase1_corrective_captions_v1'
MIX=ROOT.parent/'phase1_real_speech_music_v2_curated_half_v1/mixed_dev_v1'
SPLITS=('train','valid')
ARMS=('baseline','lower_start','lp_background','combined')
CLASSES=('LP','SH','UN','QN','none')
TARGET={'LP':450,'SH':450,'UN':450,'QN':450,'none':200}
PROMPT='Reference audio: <audio>\nProcessed audio: <audio>\nCompare the second clip with the first. Identify the change as LP (bandwidth limitation), SH (spectral holes), UN (tonal detail replaced by noise), QN (added signal-shaped noise), or none. Describe the difference in one or two sentences. Return JSON with degradation_type and description.'
def rows(path):
    with open(path) as stream:
        yield from map(json.loads,stream)
def write(path,rs):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w') as f:
        for r in rs:f.write(json.dumps(r,allow_nan=False,ensure_ascii=False)+'\n')
    tmp.replace(path)
def digest(s):return hashlib.sha256(('sh-pilot-v1/'+str(s)).encode()).hexdigest()
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()
def db(x,y):return float(10*np.log10(max(float(x),1e-30)/max(float(y),1e-30)))
def example(m,blind=False):
    msgs=[dict(role='user',content=PROMPT)]
    if not blind:msgs.append(dict(role='assistant',content=json.dumps(dict(degradation_type=m['artifact'],description=m['description']),ensure_ascii=False)))
    return dict(messages=msgs,audios=m['paths'])
