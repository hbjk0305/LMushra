"""Publish the independent identity layer and validate a small qualification fixture."""
from curate import *
def main():
 d=connect()
 folder=W/'manifests';folder.mkdir(exist_ok=True)
 ids=[json.loads(r[0]) for r in d.execute('select record from identities order by id')]
 assert len(ids)==25872
 out=[]
 for r in ids:
  x,y=r['audios'];assert x==y and r['residual']['kind']=='virtual_zero' and r['relative_residual_energy']==0 and Path(x).is_file()
  out.append(dict(r,estimated_quality_mean=100.,estimated_quality_loss_proxy=0.,quality_target_source='exact_identity_convention',human_mushra_score=None))
 write(folder/'identity.train.metadata.jsonl',out)
 prompt=next(lines(V2/'views/caption_sft/train.jsonl'))['messages'][0]
 fixtures=[]
 def emit(paths,txt):
  fixtures.append(dict(messages=[prompt,dict(role='assistant',content=txt)],audios=paths))
 for r in ids[:4]:emit(r['audios'],r['description'])
 counts=Counter()
 with (V2/'manifests/base_audio_index.jsonl').open('rb') as f:
  for r in lines(W/'work/qualification_decisions.jsonl'):
   i=r['id'];src=d.execute('select * from candidates where id=?',(i,)).fetchone();a=src['a']
   if r['verdict']=='reject' or counts[a]>=4:continue
   b=read_base(f,src);emit([b['audio_paths'][k] for k in ('reference','degraded')],r['text']);counts[a]+=1
 assert len(fixtures)==20
 write(W/'work/loader_fixture.jsonl',fixtures)
 save(W/'reports/identity_layer.json',dict(rows=len(out),sha256=filehash(folder/'identity.train.metadata.jsonl'),paths_equal=True,zero_residual=True,human_scores=0))
if __name__=='__main__':main()
