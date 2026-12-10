"""Prepare candidate release. Publication follows verified loader and manifest checks."""
from population import *
from contextlib import ExitStack
from collections import deque
import argparse
def epoch_ids(changed,identity,epoch):
 ids=sorted(identity,key=lambda i:sha('identity-rotation/'+i))
 assert len(ids)==25872 and len(changed)==423144
 n=21144;start=(epoch*n)%len(ids)
 reps=(ids+ids)[start:start+n]
 order=list(changed)+ids+reps
 random.Random(20261203+epoch).shuffle(order)
 return order
def epoch(d,out,epoch):
 ids=[x[0] for x in d.execute('select id from selected order by id')]
 identities=[x[0] for x in d.execute('select id from identities order by id')]
 index=dict(d.execute('select id,offset from row_offsets'))
 with (out/'train.unique.jsonl').open('rb') as src,(out/f'train.epoch{epoch}.jsonl').open('wb') as dest,(out/f'train.epoch{epoch}.ids.jsonl').open('w') as side:
  for i in epoch_ids(ids,identities,epoch):
   src.seek(index[i]);dest.write(src.readline());side.write(pack(dict(pair_id=i))+'\n')
def deliver():
 d=connect()
 out=W/'candidate';out.mkdir(exist_ok=True)
 parent=next(lines(V2/'views/caption_sft/train.jsonl'))['messages'][0]
 elig={r['reference_id']:r for r in lines(V2/'manifests/source_eligibility.jsonl') if r['eligible'] and r['split']=='train'}
 counts=Counter();gset=set();captions=Counter();sources=Counter()
 q="""select c.*,rv.action,rv.caption,rv.grade,rv.receipts from candidates c join selected s using(id) join review rv using(id) order by sortkey"""
 d.execute('create table if not exists row_offsets(id text primary key, offset integer)')
 with d, ExitStack() as st:
  d.execute('delete from row_offsets')
  dest=st.enter_context((out/'train.unique.jsonl').open('wb'));side=st.enter_context((out/'train.metadata.jsonl').open('w')); bf=st.enter_context((V2/'manifests/base_audio_index.jsonl').open('rb'))
  def emit(i,a,r,g,paths,caption,details):
   assert elig[r]['source_group']==g and paths[0].endswith(r+'.wav') and ((paths[0]==paths[1])==(a=='none'))
   d.execute('insert into row_offsets values(?,?)',(i,dest.tell()))
   ex=dict(messages=[parent,dict(role='assistant',content=caption)],audios=paths)
   dest.write((pack(ex)+'\n').encode())
   side.write(pack(dict(pair_id=i,artifact=a,reference_id=r,source_group=g,split='train',audios=paths,description=caption,human_mushra_score=None,**details))+'\n')
   counts[a]+=1;gset.add(g);captions[(a,caption)]+=1;sources[(a,g)]+=1
  for r in d.execute(q):
   b=read_base(bf,r);base=b['calibration']
   assert abs(r['quality']-base['estimated_quality_mean'])<1e-8
   emit(r['id'],r['a'],r['ref'],r['g'],[b['audio_paths'][k] for k in ('reference','degraded')],r['caption'],dict(estimated_quality_mean=r['quality'],estimated_quality_loss_proxy=base['estimated_quality_loss_proxy'],quality_target_source='odaq_mapped_proxy',mapping_id=base['mapping_id'],perceived_severity=None,v2_base_byte_offset=r['off'],decision=r['action'],grade=r['grade'],receipts=json.loads(r['receipts'])))
  for (record,) in d.execute('select record from identities order by id'):
   r=json.loads(record);assert r['residual']['kind']=='virtual_zero' and r['relative_residual_energy']==0 and os.path.isfile(r['audios'][0])
   emit(r['pair_id'],'none',r['reference_id'],r['source_group'],r['audios'],r['description'],dict(estimated_quality_mean=100.,estimated_quality_loss_proxy=0.,quality_target_source='exact_identity_convention',mapping_id=None,perceived_severity='none',decision='identity',grade='exact',receipts=[]))
 assert counts=={**dict.fromkeys(ART,105786),'none':25872} and sum(counts.values())==449016
 epoch(d,out,0)
 # Keyed ledger includes exclusions, nonselected eligible items, and all reviewed transformations.
 audit=out/'decisions.jsonl'
 with audit.open('w') as f:
  for r in d.execute("""select c.id,c.a,c.source,c.original,c.published,rv.action,rv.caption,rv.grade,rv.receipts,s.id is not null from candidates c left join review rv using(id) left join selected s using(id) order by c.id"""):
   i,a,origin,old,pub,action,caption,grade,receipts,keep=r
   reason='selected' if keep else 'not_reached_within_stratum' if action is None else 'failed_review' if grade=='reject' else 'stratum_quota'
   f.write(pack(dict(pair_id=i,artifact=a,source=origin,original=old,published=pub,decision=action,caption=caption,grade=grade,selection=reason,receipts=json.loads(receipts or '[]'))) +'\n')
 # Same number per artifact and source group, selected independently of text.
 remaining=sources.copy();sample={a:[] for a in ART};basefreq=Counter();sampleout=[]
 with (V2/'manifests/base_audio_index.jsonl').open('rb') as bf:
  for r in d.execute('select * from candidates order by id'):
   key=(r['a'],r['g'])
   if remaining[key]<=0:continue
   remaining[key]-=1;basefreq[r['a'],r['published']]+=1
   sample[r['a']].append((sha('baseline-test/'+r['id']),r['id']))
  for a,ids in sample.items():
   rr=[]
   for _,i in sorted(ids)[:250]:
    r=dict(d.execute('select * from candidates where id=?',(i,)).fetchone());r['facts']=facts(read_base(bf,r));rr.append(r)
   for r,(rid,grade) in zip(rr,review('baseline-'+a,rr,[r['published'] for r in rr])):sampleout.append(dict(id=r['id'],artifact=a,grade=grade,receipt=rid,arm='random'))
   rr=[]
   for row in d.execute(q.replace('order by sortkey','where c.a=? order by c.id limit 250'),(a,)):
    r=dict(row);r['facts']=facts(read_base(bf,r));rr.append(r)
   for r,(rid,grade) in zip(rr,review('selected-'+a,rr,[r['caption'] for r in rr])):sampleout.append(dict(id=r['id'],artifact=a,grade=grade,receipt=rid,arm='curated'))
 write(W/'reports/comparison_sample.jsonl',sampleout)
 assert all(v==0 for (a,g),v in remaining.items() if a!='none')
 stats=dict(unique=counts,exposures={'none':47016,**dict.fromkeys(ART,105786)},groups=len(gset),unique_captions_by_artifact={a:sum(1 for k in captions if k[0]==a) for a in ART},random_unique_captions_by_artifact={a:sum(1 for k in basefreq if k[0]==a) for a in ART},sample_grades=Counter('/'.join([r['arm'],r['artifact'],r['grade']]) for r in sampleout),selected_actions=dict(d.execute('select action,count(*) from selected join review using(id) group by action')))
 save(W/'reports/distribution.json',stats)
if __name__=='__main__':
 if len(sys.argv)==1:deliver()
 else:
  e=int(sys.argv[1]);assert e>0
  epoch(connect(),W/'release',e)
