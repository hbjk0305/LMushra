import hashlib, json, math, os, random, re, sqlite3, sys, time
from pathlib import Path
from collections import Counter, defaultdict
W=Path(__file__).resolve().parents[1]
ROOT=W.parents[1]
V1=ROOT/'production/phase1_real_speech_music_v1'
CK=V1/'manifests/checkpoint_1000000'
CAP=ROOT/'annotations/caption-poc-fast-v3/run/snapshots/population_1000000/calibrated_llm'
PG=ROOT/'experiments/abx/perceptual_grounding_v2'
sys.path.insert(0,str(PG/'scripts'))
from common import wider
ART=('LP','SH','UN','QN')
SEED=20261128
IDENT='The processed audio is identical to the reference.'
PROMPT='Reference: <audio>\nProcessed: <audio>\n\nCompare processed to reference. Return JSON with artifact, estimated_severity, and a brief description.'
def pack(x): return json.dumps(x,separators=(',',':'),ensure_ascii=False,allow_nan=False)
def put(f,x): f.write(pack(x)+'\n')
def save(p,x): (W/p).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def rows(p):
    with Path(p).open() as f:
        for l in f: yield json.loads(l)
def sid(*s): return hashlib.sha256(pack(s).encode()).hexdigest()[:32]
def digest(p): 
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''): h.update(chunk)
    return h.hexdigest()
def db():
    c=sqlite3.connect(W/'audit/index.sqlite')
    c.execute('pragma cache_size=-300000');c.execute('pragma temp_store=memory')
    return c
def row(paths,answer,structured=False):
    return dict(messages=[dict(role='user',content=PROMPT if structured else FREE),dict(role='assistant',content=pack(answer) if structured else answer)],audios=paths)
FREE=json.loads(next(open(CK/'valid.jsonl')))['messages'][0]['content']
def readat(f,off):
    f.seek(off);return json.loads(f.readline())
def energy(x,y):
    import numpy as np
    return float(np.sum((y-x)**2)/np.sum(x*x))
def baseline(ec,ew,ex):
    if ex==0: return float(ec==0) if ec!=ew else .5
    def distance(e): return abs(10*math.log10(e/ex)) if e else math.inf
    a,b=distance(ec),distance(ew)
    if a==b or abs(a-b)<1e-7:return .5
    return float(a<b)

