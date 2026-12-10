"""Validate membership against full published SFT and index candidates by stable pair ID."""
from pilot_io import *
from collections import Counter
import sqlite3, re
def main():
 d=sqlite3.connect(W/'work/build.sqlite')
 d.execute("PRAGMA temp_store=MEMORY")
 d.execute("create table if not exists candidates(id text primary key,a text,g text,ref text,corpus text,lev text,quality real,off integer,source text,published text,original text,sortkey text)")
 d.execute("create table if not exists identities(id text primary key,record text)")
 with d:
  d.execute('delete from candidates');d.execute('delete from identities')
  src=sqlite3.connect((V2/'audit/index.sqlite').as_uri()+'?mode=ro',uri=True)
  identity={r['reference_id']:r for r in lines(V2/'manifests/virtual_identities.jsonl') if r['split']=='train'}
  query="""select p.id,p.a,r.g,p.ref,r.corpus,p.lev,p.q,p.off,c.action,coalesce(c.description,t.technical),c.off,t.refpath,t.degpath
  from p join refs r using(ref) join inputs t on t.id=p.id left join captions c on c.id=p.id where r.ok and p.split='train'"""
  # Match named path/ID keys, independent of export ordering.
  records={r[0]:r for r in src.execute(query)}
  counts=Counter()
  with (C/'train.jsonl').open('rb') as v1:
   for row in lines(V2/'views/caption_sft/train.jsonl'):
    rp,dp=row['audios'];text=row['messages'][1]['content']
    if rp==dp:
     r=identity[Path(rp).stem];assert r['audios']==[rp,dp] and r['relative_residual_energy']==0 and r['description']==text
     d.execute('insert into identities values(?,?)',(r['pair_id'],pack(r)));continue
    i=Path(dp).parent.name
    _,a,g,ref,corpus,lev,q,off,act,pub,pos,rpath,dpath=records.pop(i)
    assert rp==str(ROOT/'production/phase1_real_speech_music_v1'/rpath) and dp==str(ROOT/'production/phase1_real_speech_music_v1'/dpath) and pub==text
    orig=''
    if pos is not None:
     v1.seek(pos);old=json.loads(v1.readline());assert old['audios']==[rp,dp];orig=old['messages'][-1]['content']
    d.execute('insert into candidates values(?,?,?,?,?,?,?,?,?,?,?,?)',(i,a,g,ref,corpus,lev,q,off,act or 'missing',pub,orig,sha('curated-half-v1/'+i)))
    counts[a]+=1
  assert not records and sum(counts.values())==872175 and d.execute('select count(*) from identities').fetchone()[0]==25872
 d.execute('create index if not exists strata on candidates(a,corpus,lev,sortkey)')
 save(W/'work/prepared.json',dict(changed=counts,identities=25872))
if __name__=='__main__':main()
