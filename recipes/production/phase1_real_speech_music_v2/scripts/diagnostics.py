from shared import *
import numpy as np, soundfile as sf
def main():
    c=db();extra=list(rows(W/'manifests/targeted_audio.jsonl'));d=W/'views/abx_extended';d.mkdir(exist_ok=True);summary={}
    for split in ('train','valid'):
        rng=random.Random(str(SEED)+split+'hard');stats=Counter()
        with (d/(split+'.jsonl')).open('w') as f,(d/(split+'.key.jsonl')).open('w') as k:
            for artifact in ('gain_change','QN'):
                bank=[r for r in extra if r['split']==split and r['artifact']==artifact];rng.shuffle(bank)
                picks=[]
                for a in bank:
                    opts=[r for r in bank if r['source_group']!=a['source_group'] and r['domain']==a['domain']]
                    if not opts:continue
                    x=rng.choice(opts)
                    for query_is_un in (True,False):
                        y=rng.randrange(2);picks.append((a,x,query_is_un))
                sides=[0,1]*(len(picks)//2);rng.shuffle(sides)
                for (a,x,use_un),y in zip(picks,sides):
                    u=a['target_UN_pair_id'];alt=a['pair_id'];correct,wrong=(u,alt) if use_un else (alt,u)
                    aa,bb=(wrong,correct) if y else (correct,wrong)
                    xx=x['target_UN_pair_id'] if use_un else x['pair_id']
                    i=sid('abx-extra',aa,bb,xx)
                    e1,e2=a['target_relative_residual_energy'],a['relative_residual_energy'];ex=x['target_relative_residual_energy'] if use_un else x['relative_residual_energy']
                    credit=baseline(e1,e2,ex) if use_un else baseline(e2,e1,ex)
                    put(f,dict(trial_id=i,a=aa,b=bb,x=xx));put(k,dict(trial_id=i,task='T6-extension',split=split,answer=y,artifact_contrast=['UN',artifact],source_groups=[a['source_group'],x['source_group']],energy_only_credit=credit))
                    stats[artifact]+=1;stats[artifact+'_credit']+=credit
        summary[split]=stats
    save('audit/diagnostic_abx.json',summary)
    matches=defaultdict(list)
    for r in extra:matches[r['reference_id']].append(r['pair_id'])
    with (W/'manifests/counterfactual_extensions.jsonl').open('w') as f:
        for ref,ids in sorted(matches.items()):put(f,dict(group_id=sid('group',ref),reference_id=ref,additional_pair_ids=ids))
    # Three schema fixtures for the existing three-directory Swift smoke harness.
    contract=W/'audit/loader_fixtures'
    for split,tag in [('train','train'),('valid','val')]:
        refs=list(c.execute('select ref,path from refs where ok and split=? order by ref limit 2',(split,)))
        audio=[([p,p],'none',IDENT) for ref,p in refs]
        for a in ART:
            v=c.execute("select t.refpath,t.degpath,t.technical from p join refs r using(ref) join inputs t using(id) where r.ok and p.split=? and p.a=? order by p.id limit 1",(split,a)).fetchone()
            audio.append(([str(V1/v[0]),str(V1/v[1])],a,v[2]))
        for kind in ('gain_change','LP'):
            item=next(r for r in extra if r['split']==split and r['artifact']==kind)
            audio.append((item['audios'],kind,'A constant gain was applied.' if kind=='gain_change' else 'A low-pass filter was applied.'))
        for folder,mode in [('technical_template','free'),('metadata_llm','structured'),('calibrated_llm','published')]:
            loc=contract/folder;loc.mkdir(parents=True,exist_ok=True)
            with (loc/(tag+'.jsonl')).open('w') as f:
                if mode=='published':
                    # Exercise exact rows emitted by the release with unique cases and reference/reference.
                    selected={};idrow=None
                    for v in rows(W/'views/caption_sft'/(split+'.jsonl')):
                        a,b=v['audios'];kind='none' if a==b else Path(b).relative_to(V1).parts[1]
                        if kind not in selected:selected[kind]=v
                        if len(selected)==5:break
                    for v in selected.values():put(f,v)
                else:
                    for paths,a,text in audio:put(f,row(paths,dict(artifact=a,estimated_severity='none' if a=='none' else None,description=text),True) if mode=='structured' else row(paths,text))
if __name__=='__main__':main()

