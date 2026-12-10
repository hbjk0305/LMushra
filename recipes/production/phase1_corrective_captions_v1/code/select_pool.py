"""Select matched references from the authoritative mixed training population; hash-based sampling only."""
import json, sqlite3, hashlib, re
from collections import defaultdict, Counter, deque
from pathlib import Path
W=Path(__file__).resolve().parents[1]; H=W.parent/'phase1_real_speech_music_v2_curated_half_v1'; D=H/'mixed_dev_v1'
def rank(x):return hashlib.sha256(('corrective-08/'+str(x)).encode()).digest()
def lines(p):
    with p.open() as f: yield from map(json.loads,f)
def write(p,rs):
    with p.open('w') as f:
        for r in rs:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
def balanced_refs(refs, info):
    groups=defaultdict(lambda:defaultdict(list))
    for ref in refs:
        corpus,g=info[ref];groups[corpus][g].append(ref)
    pools={}
    for corpus,gs in groups.items():
        walks=deque(deque(sorted(v,key=rank)) for _,v in sorted(gs.items(),key=lambda kv:rank(kv[0])))
        out=[]
        while walks:
            queue=walks.popleft();out.append(queue.popleft())
            if queue:walks.append(queue)
        pools[corpus]=deque(out)
    ordered=[]
    while any(pools.values()):
        for corpus in sorted(pools):
            if pools[corpus]:ordered.append(pools[corpus].popleft())
    return ordered
def main():
    eligible={r['pair_id'] for r in lines(D/'train.balanced.ids.jsonl')}
    valid=list(lines(D/'valid.metadata.jsonl')); vg={r['source_group'] for r in valid}; vr={r['reference_id'] for r in valid}
    vp={r['source_eligibility'].get('parent_sha256') for r in valid}-{None}
    conn=sqlite3.connect((H/'work/build.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
    by=defaultdict(lambda:defaultdict(list));info={}
    for i,a,g,ref,c,q in conn.execute('select c.id,c.a,c.g,c.ref,c.corpus,c.quality from candidates c join selected using(id)'):
        if i in eligible and a in ('LP','SH','UN','QN'):
            assert g not in vg and ref not in vr
            by[ref][a].append((i,q));info[ref]=c,g
    ordered=balanced_refs([ref for ref,v in by.items() if len(v)==4],info)
    assert len(ordered)>1500
    # Reserve 250 interleaved source excerpts for the separate extrapolated supplement only.
    selected={};extra_refs=set(ordered[:1500:6]);remaining=[ref for ref in ordered if ref not in extra_refs];add_identity=set(remaining[:1650])
    for j,ref in enumerate(remaining[:1050]+sorted(extra_refs,key=rank)):
        v=by[ref]; sh=min(v['SH'],key=lambda x:rank(x[0]))
        for a,items in v.items():
            if ref in extra_refs and a!='SH':continue
            chosen=min(items,key=lambda x:(abs(x[1]-sh[1]),rank(x[0]))) if a=='LP' and j%4 else min(items,key=lambda x:rank(x[0]))
            selected[chosen[0]]=j
    found=[]
    with (D/'train.metadata.jsonl').open('rb') as f:
        while True:
            offset=f.tell();line=f.readline()
            if not line:break
            pid=line.split(b'"',4)[3].decode()
            if pid not in selected and len(pid)!=32:continue
            row=json.loads(line);a=row['artifact'];ref=row['reference_id']
            if pid not in selected and (a!='none' or ref not in add_identity):continue
            assert pid==row['pair_id'] and pid in eligible and row['caption_split']=='train'
            assert row['source_group'] not in vg and ref not in vr and row['source_eligibility'].get('parent_sha256') not in vp
            assert row['source_eligibility']['eligible']
            b=row['v2_pair']; paths=row['curated_sidecar']['audios']
            assert len(paths)==2
            if a!='none':assert Path(paths[1]).parent.name==pid and b['audio_paths']['degraded']==paths[1]
            else:assert paths[0]==paths[1] and row['estimated_quality_mean']==100
            ret={k:row.get(k) for k in ('pair_id','artifact','reference_id','source_group','corpus','domain','estimated_quality_mean','estimated_quality_category','description','parameters','processing_level')}
            ret.update(parent_offset=offset,paths=paths,ordinal=selected.get(pid,9999),supp_candidate=ref in extra_refs,parent_sha256=row['source_eligibility'].get('parent_sha256'),measurements=b.get('measurements',{}),sha256=b.get('sha256',{}))
            if a=='SH':
                mask=row['metadata']['degradation']['mask'];ret['mask']=dict(path=str(Path(row['production_record']['source_dataset'])/mask['path']),sha256=mask['sha256'])
            found.append(ret)
    assert selected.keys()<=set(x['pair_id'] for x in found)
    write(W/'work/pool.jsonl',found)
    print('candidate pool',Counter((r['artifact'],r['supp_candidate']) for r in found),'corpora',Counter(info[ref][0] for ref in ordered[:1300]),flush=True)
if __name__=='__main__':main()
