from shared import *
def main():
    c=db(); rs=list(c.execute('select ref,g,corpus,domain,parent,parenthash,segment,wider,split,path from refs order by ref'))
    group_split=defaultdict(set);parents=defaultdict(set);ref_split=defaultdict(set);work=defaultdict(set); contexts=defaultdict(set)
    for ref,g,corp,dom,par,ph,seg,w,sp,path in rs:
        group_split[g].add(sp);parents[ph].add(sp);ref_split[ref].add(sp)
        for k in json.loads(w):
            contexts[k].add(sp)
            if any('|' + key + '|' in k for key in ['work','opus','catalog','book','song']):work[k].add(sp)
    hold=defaultdict(set); formal=defaultdict(set); files={}
    for name in ('historical_valid_provenance','dev_provenance','02a_dev_bank','02b_generalization','02b_interventions_ood'):
        path=PG/'manifests'/(name+'.jsonl');files[str(path)]=digest(path)
        for r in rows(path):
            if name!='historical_valid_provenance':
                formal['group'].add(r['group']);formal['wider'].update(r.get('wider_keys',[]))
            hold['group'].add(r['group']);hold['parent'].add(r.get('parent_sha256'));hold['ref'].add(r.get('ref_hash_key',r.get('ref')))
            for k in r.get('wider_keys',[]):
                if '|event_year|' not in k or name=='dev_provenance':hold['wider'].add(k)
    for r in rows(PG/'manifests/lock_source_reservation.jsonl'):
        hold['group'].add(r['source_id']);hold['parent'].add(r['source_provenance']['original_source_checksum_sha256'])
    # Entire DAPS corpus is reserved as an extra guard against speaker and script aliasing.
    banned=defaultdict(set)
    for ref,g,corp,dom,par,ph,seg,w,sp,path in rs:
        if g in hold['group']:banned[g].add('research_group')
        if ref in hold['ref'] or ph in hold['parent']:banned[g].add('research_hash')
        if 'daps' in corp.lower() or 'odaq' in corp.lower():banned[g].add('benchmark_corpus')
        if set(json.loads(w))&hold['wider']:banned[g].add('research_wider_key')
        if len(group_split[g])>1 or len(parents[ph])>1:banned[g].add('v1_group_or_parent_cross_split')
        if sp=='train' and any(len(work.get(k,()))>1 for k in json.loads(w)):banned[g].add('validation_work_alias')
    reasons=Counter(); eligible=Counter()
    with (W/'manifests/source_eligibility.jsonl').open('w') as f,(W/'manifests/virtual_identities.jsonl').open('w') as identity:
        for ref,g,corp,dom,par,ph,seg,w,sp,path in rs:
            exclusions=sorted(banned[g])
            if sp=='valid':
                exclusions=[x for x in exclusions if x not in ('research_group','research_wider_key','research_hash')]
                if g in formal['group'] or set(json.loads(w))&formal['wider']: exclusions.append('formal_development')
                if ph in hold['parent'] or ref in hold['ref']: exclusions.append('previously_examined_parent_or_ref')
            ok=not exclusions
            c.execute('update refs set ok=?,reason=? where ref=?',(int(ok),pack(exclusions),ref))
            put(f,dict(reference_id=ref,source_group=g,parent_sha256=ph,recording=par,corpus=corp,split=sp,wider_keys=json.loads(w),eligible=ok,reasons=exclusions))
            if not ok:reasons.update(exclusions);continue
            eligible[sp]+=1
            put(identity,dict(pair_id=sid('identity-v2',ref),reference_id=ref,source_group=g,split=sp,corpus=corp,domain=dom,artifact='none',estimated_severity='none',description=IDENT,audios=[path,path],residual={'kind':'virtual_zero','samples':441000,'sample_rate':44100,'channels':1,'dtype':'float64'},relative_residual_energy=0))
    c.commit();save('audit/splits.json',dict(input_references=len(rs),eligible_identity=dict(eligible),excluded_groups=sum(bool(v) for v in banned.values()),exclusion_reasons_nonexclusive=reasons,observed_cross_split_groups=sum(len(v)>1 for v in group_split.values()),observed_cross_split_parent_hashes=sum(len(v)>1 for v in parents.values()),cross_split_contexts=dict(Counter(k.split('|')[1] for k,v in contexts.items() if len(v)>1)),research_reservation_counts={k:len(v-{None}) for k,v in hold.items()},source_files=files,unresolved='Event year outside prespecified 2018 and shared charts across independent performances are context flags. Unknown performer aliases, edits and pretrained exposure remain possible.'))
if __name__=='__main__':main()

