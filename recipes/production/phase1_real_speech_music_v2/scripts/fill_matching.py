from shared import *
from abx import Pair
import bisect
def main():
    c=db();split='train';base=W/'views/abx';keys=list(rows(base/'train.key.jsonl'));trials=list(rows(base/'train.jsonl'))
    initial=sum(k['task']=='T6' for k in keys);n=1500-initial
    if not n:return
    matches=[m for m in rows(W/'manifests/energy_matches.jsonl') if m['split']=='train' and m['contrast']=='UN/QN']
    bank={};pools=defaultdict(list);rng=random.Random(SEED+6)
    for v in c.execute("select p.id,p.a,p.ref,r.g,r.domain,r.corpus,p.lev,p.e,p.q,p.lo,p.hi from p join refs r using(ref) where r.ok and r.split='train' and p.a in ('UN','QN') order by p.id"):
        p=Pair(*v);bank[p.id]=p;pools[p.dom,p.a].append(p)
    en={}
    for k,ps in pools.items():ps.sort(key=lambda z:z.e);en[k]=[p.e for p in ps]
    used={(tuple(sorted((r['a'],r['b']))),r['x']) for r in trials};extra=[];attempts=0
    while len(extra)<n and attempts<200*n:
        attempts+=1
        anchor=rng.choice(matches);m,w=(bank[i] for i in anchor['pair_ids'])
        if rng.randrange(2):m,w=w,m
        key=(m.dom,m.a);left=bisect.bisect_left(en[key],max(m.e,w.e)*10**(-.2));right=bisect.bisect_right(en[key],min(m.e,w.e)*10**.2)
        if left==right:continue
        x=pools[key][rng.randrange(left,right)];s=baseline(m.e,w.e,x.e);u=(tuple(sorted((m.id,w.id))),x.id)
        if x.g==m.g or u in used or s!=len(extra)%2:continue
        used.add(u);extra.append((m,w,x,s))
    if len(extra)%2:extra.pop()
    sides=[0,1]*(len(extra)//2);rng.shuffle(sides)
    with (base/'train.jsonl').open('a') as f,(base/'train.key.jsonl').open('a') as kf:
        for (m,w,x,s),y in zip(extra,sides):
            a,b=(w,m) if y else (m,w);i=sid('abx','T6',a.id,b.id,x.id)
            put(f,dict(trial_id=i,a=a.id,b=b.id,x=x.id))
            put(kf,dict(trial_id=i,task='T6',answer=y,split='train',artifact_contrast=['QN','UN'],source_groups=[m.g,x.g],domain=x.dom,energy_only_credit=s,energy_db=[10*math.log10(v.e) for v in (a,b,x)],proxy_margin=None))
    save('audit/matched_supplement.json',dict(initial=initial,added=len(extra),attempts=attempts))
if __name__=='__main__':main()

