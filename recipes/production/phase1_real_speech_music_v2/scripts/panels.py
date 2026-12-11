from shared import *
from contextlib import ExitStack
def main():
    c=db();panels=defaultdict(list);extra=list(rows(W/'manifests/targeted_audio.jsonl'))
    qry="select p.id,a,p.ref,r.g,r.domain from p join refs r using(ref) where r.ok and r.split='valid' order by p.id"
    buckets=defaultdict(lambda:defaultdict(list))
    for i,a,ref,g,dom in c.execute(qry):
        panels['eligible_changed'].append((dict(pair_id=i),dict(artifact=a,source_group=g,reference_id=ref)))
        buckets[ref][a].append((i,g))
    for n,(ref,byart) in enumerate(sorted(buckets.items())):
        names=sorted(byart);a=names[n%len(names)];pool=byart[a];i,g=pool[n%len(pool)];ident=sid('identity-v2',ref)
        for case,label in [(i,a),(ident,'none')]:panels['identity_changed'].append((dict(pair_id=case),dict(artifact=label,digitally_changed=label!='none',reference_id=ref,source_group=g)))
    for r in rows(W/'manifests/energy_matches.jsonl'):
        if r['split']=='valid':panels['energy_matched'].append((dict(case_id=r['id'],pair_ids=r['pair_ids']),dict(reference_id=r['reference_id'],source_group=r['source_group'],artifact_contrast=r['contrast'],delta_db=r['delta_db'],origin='v1_strict')))
    for r in extra:
        if r['split']!='valid':continue
        a=r['artifact'];i=r['pair_id'];ref=r['reference_id'];g=r['source_group']
        if a=='QN':
            panels['energy_matched'].append((dict(case_id=sid('panel',i),pair_ids=[r['target_UN_pair_id'],i]),dict(reference_id=ref,source_group=g,artifact_contrast='UN/QN',delta_db=abs(10*math.log10(r['relative_residual_energy']/r['target_relative_residual_energy'])),origin='targeted_control')))
        elif a=='gain_change':
            panels['gain_only_hard_negatives'].append((dict(case_id=sid('panel',i),pair_ids=[r['target_UN_pair_id'],i]),dict(reference_id=ref,source_group=g,artifact_contrast='UN/gain_change',target_type='diagnostic',quality_proxy=None)))
        else:
            panels['alternative_operator'].append((dict(pair_id=i),dict(artifact='LP',operator=r['operator'],source_group=g,reference_id=ref,quality_proxy=None)))
    summary={}
    for name,items in panels.items():
        rand=random.Random(str(SEED)+name);rand.shuffle(items)
        dest=W/'views/evaluation'/name;dest.mkdir(parents=True,exist_ok=True)
        with (dest/'valid.jsonl').open('w') as x,(dest/'valid.key.jsonl').open('w') as y:
            for n,(case,key) in enumerate(items):
                if 'pair_ids' in case:
                    # Order the two interventions independently of family.
                    if n%2:case['pair_ids'].reverse()
                    key['first_artifact'],key['second_artifact']=(key['artifact_contrast'].split('/')[::-1] if n%2 else key['artifact_contrast'].split('/'))
                put(x,case);put(y,dict(id=case.get('case_id',case.get('pair_id')),**key))
        summary[name]=len(items)
    # Draw up to 64 distinct training groups per family. No development mistakes enter this queue.
    seen=defaultdict(set);nflags=Counter();ids=defaultdict(list)
    sql="""select p.id,p.a,r.g,c.flags,c.md,t.technical,p.off from captions c join p using(id) join refs r using(ref) join inputs t using(id)
    where p.split='train' and r.ok and c.action='review' order by p.id"""
    dest=W/'views/caption_review_pilot';dest.mkdir(exist_ok=True)
    with (dest/'train.jsonl').open('w') as f,(CAP/'train.metadata.jsonl').open('rb') as metas,(W/'manifests/base_audio_index.jsonl').open('rb') as base:
        for i,a,g,flags,off,tech,bo in c.execute(sql):
            if len(seen[a])>=64 or g in seen[a]:continue
            m=readat(metas,off);b=readat(base,bo);assert m['sample_id']==b['pair_id']==i
            seen[a].add(g);rr=json.loads(flags);nflags.update(rr)
            put(f,dict(pair_id=i,artifact=a,source_group=g,source_corpus=b['dataset'],original=m['annotation']['output']['description'],conservative_target=tech,reasons=rr,operator=b['operator'],parameters=b['parameters'],affected_tf_ratio=b['measurements']['affected_tf_ratio'],measured_changed_tf_ratio=b['measurements']['measured_changed_tf_ratio'],original_status=m['annotation']['status'],review_status='pending human or independent semantic review',human_rating=None))
            if all(len(seen[a])>=64 for a in ART):break
    save('audit/panels.json',dict(validation=summary,training_caption_review={a:len(v) for a,v in seen.items()},sampled_reasons=nflags))
if __name__=='__main__':main()

