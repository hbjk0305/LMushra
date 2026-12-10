from shared import *
from contextlib import ExitStack
def export():
    c=db();pilots=defaultdict(list);cache={};counts=Counter();pilotdata={}
    for fn in sorted((W/'views/pilots').glob('*/train.ids.jsonl')):
        ids=[r['pair_id'] for r in rows(fn)];pilotdata[fn.parent]=ids;cache.update(dict.fromkeys(ids))
    for split in ('train','valid'):
        names=['pairs','artifact_classification','change_detection','caption_sft','caption_sidecars','extended_controls']
        for name in names:(W/'views'/name).mkdir(exist_ok=True)
        with ExitStack() as st:
            streams={name:st.enter_context((W/'views'/name/(split+'.jsonl')).open('w')) for name in names}
            def emit(i,paths,a,text,origin,ref,g,op,extended=False):
                sev='none' if a=='none' else None
                put(streams['pairs'],dict(pair_id=i,audios=paths))
                if extended:
                    put(streams['extended_controls'],dict(pair_id=i,artifact=a,changed=True,operator=op))
                else:
                    put(streams['artifact_classification'],dict(pair_id=i,artifact=a))
                    put(streams['change_detection'],dict(pair_id=i,digitally_changed=(a!='none')))
                    plain=row(paths,text);put(streams['caption_sft'],plain)
                    put(streams['caption_sidecars'],dict(pair_id=i,reference_id=ref,source_group=g,artifact=a,estimated_severity=sev,perceived_severity=None,description_origin=origin,split=split,prior_record=(i if a in ART else None)))
                    if i in cache:cache[i]=(plain,row(paths,dict(artifact=a,estimated_severity=sev,description=text),True))
                counts[split+'|'+origin]+=1
            qry='''select p.id,p.a,p.ref,r.g,p.op,t.refpath,t.degpath,t.technical,c.action,c.description from p join refs r using(ref) join inputs t on t.id=p.id left join captions c on c.id=p.id where r.ok and p.split=? order by p.id'''
            for i,a,ref,g,op,rp,dp,tech,action,desc in c.execute(qry,(split,)):
                emit(i,[str(V1/rp),str(V1/dp)],a,desc or tech,action or 'technical_only_caption_rejected',ref,g,op)
            for ident in rows(W/'manifests/virtual_identities.jsonl'):
                if ident['split']==split:emit(ident['pair_id'],ident['audios'],'none',IDENT,'virtual_identity',ident['reference_id'],ident['source_group'],'identity')
            for ex in rows(W/'manifests/targeted_audio.jsonl'):
                if ex['split']==split:emit(ex['pair_id'],ex['audios'],ex['artifact'],None,'extension_only',ex['reference_id'],ex['source_group'],ex['operator'],True)
    for folder,ids in pilotdata.items():
        with (folder/'caption.jsonl').open('w') as p,(folder/'structured.jsonl').open('w') as s:
            for i in ids:
                plain,struct=cache[i];put(p,plain);put(s,struct)
    save('audit/exports.json',dict(counts=counts))
def contrast():
    c=db();rng=random.Random(SEED)
    out=W/'views/contrastive_caption';out.mkdir(exist_ok=True)
    desc={'UN':'Selected tonal structure was replaced by locally shaped noise.','QN':'Locally shaped noise was added to the original signal.','gain_change':'A constant gain reduced the level of the original signal.','none':IDENT,'SH':'Selected time-frequency bands were removed from the original signal.','LP':'A low-pass filter attenuated the upper frequencies of the original signal.'}
    bets={}; pairs={}
    def register(i,a,w,g,ref,why):
        key=(i,a,w);bets[key]=dict(pair_id=i,reference_id=ref,source_group=g,positive=desc[a],negative=desc[w],claim=why,positive_evidence='exact digital identity' if a=='none' else 'known applied operator',negative_evidence='mutually exclusive intervention on this single-operator pair',provenance='deterministic templates v2',split='train')
    matches=[r for r in rows(W/'manifests/energy_matches.jsonl') if r['split']=='train' and r['contrast']=='UN/QN'];rng.shuffle(matches)
    for m in matches[:160]:
        u,q=m['pair_ids'];g=m['source_group'];ref=m['reference_id'];register(u,'UN','QN',g,ref,'replacement vs addition');register(q,'QN','UN',g,ref,'addition vs replacement')
    for ex in rows(W/'manifests/targeted_audio.jsonl'):
        if ex['artifact']=='gain_change' and ex['split']=='train':
            i=ex['pair_id'];g=ex['source_group'];ref=ex['reference_id'];u=ex['target_UN_pair_id'];register(i,'gain_change','UN',g,ref,'uniform gain vs replacement');register(u,'UN','gain_change',g,ref,'replacement vs uniform gain')
    ids=list(rows(W/'views/pilots/identity_20/train.ids.jsonl'));rng.shuffle(ids);sel=Counter()
    for rr in ids:
        i=rr['pair_id'];r=c.execute('select a,ref,g from p join refs using(ref) where id=?',(i,)).fetchone()
        if not r:continue
        a,ref,g=r
        if sel[a]>=35:continue
        sel[a]+=1;register(i,a,'none',g,ref,'digital change vs identity');register(sid('identity-v2',ref),'none',a,g,ref,'identity vs fabricated change')
        if a=='LP':
            with (W/'manifests/base_audio_index.jsonl').open('rb') as f:b=readat(f,c.execute('select off from p where id=?',(i,)).fetchone()[0])
            edge=b['parameters']['cutoff_hz'];other=edge+4500 if edge<=10500 else edge-4500
            fmt=lambda hz:f'The low-pass passband edge was set to {hz/1000:.2f} kHz.'
            bets[i,'band',other]=dict(pair_id=i,reference_id=ref,source_group=g,positive=fmt(edge),negative=fmt(other),claim='logged passband edge vs conflicting setting',positive_evidence='operator cutoff_hz',negative_evidence='4.5 kHz difference from logged value',provenance='technical attribution, audibility unknown',split='train')
    items=list(bets.values());rng.shuffle(items)
    with (out/'train.jsonl').open('w') as f:
        for r in items:put(f,r)
    save('audit/contrastive.json',dict(rows=len(items),groups=len({r['source_group'] for r in items}),unique_pairs=len({r['pair_id'] for r in items}),claims=Counter(r['claim'] for r in items)))
if __name__=='__main__':export();contrast()

