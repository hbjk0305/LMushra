from shared import *
import argparse,itertools
from collections import deque
def quotas(n,fraction,mix):
    identity=round(n*fraction);left=n-identity;s=sum(mix.values())
    exact={k:left*v/s for k,v in mix.items()};counts={k:int(v) for k,v in exact.items()}
    for k in sorted(mix,key=lambda k:(counts[k]-exact[k],k))[:left-sum(counts.values())]:counts[k]+=1
    return dict(counts,none=identity)
def stream(pool,rng):
    # One exposure per active group per cycle. Interleave corpora before
    # exhausting the group list. Rotate strata within a recording group.
    while True:
        groups=defaultdict(lambda:defaultdict(list));corpora=defaultdict(list)
        for i,g,cor,st in pool:groups[g][st].append(i)
        for _,g,cor,_ in pool:
            if g in groups and isinstance(groups[g],dict):
                st=list(groups[g].values());rng.shuffle(st)
                for ids in st:rng.shuffle(ids)
                groups[g]=deque(st);corpora[cor].append(g)
        queues=[]
        for cor in sorted(corpora):
            gs=corpora[cor];rng.shuffle(gs);queues.append(deque(gs))
        rng.shuffle(queues);order=[]
        while queues:
            for q in queues:order.append(q.popleft())
            queues=[q for q in queues if q]
        active=deque(order)
        while active:
            g=active.popleft();q=groups[g];ids=q.popleft();yield ids.pop()
            if ids:q.append(ids)
            if q:active.append(g)
def main(n=4000,split='train',output='pilots'):
    c=db();pools=defaultdict(list); info={}
    query='select p.id,p.a,r.g,r.corpus,r.domain,p.lev,p.op,p.q from p join refs r using(ref) where r.ok=1 and r.split=? order by p.id'
    for i,a,g,cor,dom,lev,op,q in c.execute(query,(split,)):
        st=(dom,lev,op,int(q//20));pools[a].append((i,g,cor,st));info[i]=(g,cor,dom,lev,op,int(q//20))
    for ref,g,cor,dom in c.execute('select ref,g,corpus,domain from refs where ok=1 and split=? order by ref',(split,)):
        i=sid('identity-v2',ref);pools['none'].append((i,g,cor,('identity',)));info[i]=(g,cor,dom,'identity','virtual_identity',None)
    mix={a:len(pools[a]) for a in ART}; summary={}
    for name,f,m in [('original_distribution',0,mix)]+[(f'identity_{p:02d}'+suffix,p/100,weights) for p in (5,10,20) for suffix,weights in [('',dict.fromkeys(ART,1)),('_original_artifacts',mix)]]:
        targets=quotas(n,f,m); picks=[];meta=Counter();gs=Counter();cs=Counter()
        for a,num in targets.items():
            gen=stream(pools[a],random.Random(str(SEED)+split+a));picks.extend((i,a) for i in itertools.islice(gen,num))
        random.Random(SEED).shuffle(picks)
        folder=W/'views'/output/name;folder.mkdir(parents=True,exist_ok=True)
        with (folder/(split+'.ids.jsonl')).open('w') as out:
            for i,a in picks:
                put(out,dict(pair_id=i));g,cor,dom,lev,op,q=info[i];gs[g]+=1;cs[cor]+=1;meta[pack([a,dom,op,lev,q])]+=1
        summary[name]=dict(exposures=targets,unique_pairs=len(set(i for i,a in picks)),groups=len(gs),max_group_exposures=max(gs.values()),corpus_exposures=cs,strata=meta,epoch_repetition={a:num/len(pools[a]) for a,num in targets.items()},unique_supply={a:len(v) for a,v in pools.items()})
    save('audit/sampling_'+split+'_'+str(n)+'.json',summary)
    save('configs/sampling.json',dict(version='v2.1',seed=SEED,identity_exposure=[0,.05,.1,.2],remaining=['equal_artifacts','proportional_to_eligible_artifact_supply'],full_epoch='python scripts/sample.py --exposures N --output custom',replacement='Each class exhausts all eligible unique pairs before another pass. Within a pass cycle source groups, interleave corpora and rotate nonempty domain/operator/level/20-point proxy strata.',deployment_prior='unknown'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--exposures',type=int,default=4000);p.add_argument('--split',default='train',choices=['train','valid']);p.add_argument('--output',default='pilots');a=p.parse_args();assert a.exposures>0;main(a.exposures,a.split,a.output)

