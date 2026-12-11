import hashlib,json,os,time
from pathlib import Path
W=Path(__file__).resolve().parents[1]
ROOT=W.parents[1]
V2=ROOT/'production/phase1_real_speech_music_v2'
C=ROOT/'annotations/caption-poc-fast-v3/run/snapshots/population_1000000/calibrated_llm'
MODEL=Path('/data/tingyup2/projects/AudioLM/caption-poc-fast-v3/models/Qwen3-32B')
REV='9216db5781bf21249d130ec9da846c4624c16137'
ART=('LP','SH','UN','QN')
def pack(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def sha(x):return hashlib.sha256(x.encode()).hexdigest()
def filehash(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
 return h.hexdigest()
def lines(path):
 with open(path) as f:
  for line in f:yield json.loads(line)
def write(path,rr):
 tmp=path.with_suffix(path.suffix+'.tmp')
 with tmp.open('w') as f:
  for r in rr:f.write(pack(r)+'\n')
 tmp.replace(path)
def save(path,obj):path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')

