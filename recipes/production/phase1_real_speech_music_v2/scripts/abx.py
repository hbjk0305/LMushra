from shared import *
import bisect,itertools
from collections import namedtuple
Pair=namedtuple('Pair','id a ref g dom corpus level e q lo hi')
def loadbank(split,limit=5000):
    c=db()
    from sample import stream
    refs=list(c.execute('select ref,g,corpus,domain from refs where ok=1 and split=? order by ref',(split,)))
    order=stream([(ref,g,cor,(dom,)) for ref,g,cor,dom in refs],random.Random(SEED))
    take=set(itertools.islice(order,min(limit,len(refs))))
    bank=defaultdict(list)
    for ref,g,cor,dom in refs:
        if ref in take:bank[ref].append(Pair(sid('identity-v2',ref),'none',ref,g,dom,cor,None,0,None,None,None))
    for v in c.execute('select p.id,p.a,p.ref,r.g,r.domain,r.corpus,p.lev,p.e,p.q,p.lo,p.hi from p join refs r using(ref) where r.ok and r.split=? order by p.id',(split,)):
        if v[2] in take:bank[v[2]].append(Pair(*v))
    return bank
def quality_margin(m,w,x):
    # Conservative sufficient rule over the Cartesian product of the three conditional bands.
    far=max(abs(x.lo-m.hi),abs(x.hi-m.lo))
    near=max(0,x.lo-w.hi,w.lo-x.hi)
    return near-far
def generate(split,limit=5000,scale=1,release=None):
    rng=random.Random(str(SEED)+split); bank=loadbank(split,limit)
    strata=defaultdict(list); xpool=defaultdict(list)
    for ref,items in bank.items():
        ident=items[0];strata[ident.corpus].append(items)
        for item in items:xpool[item.dom,item.a].append(item)
    choices=list(strata); energies={}
    for k,v in xpool.items():
        v.sort(key=lambda p:p.e);energies[k]=[p.e for p in v]
    out=(release or W/'views')/'abx';out.mkdir(exist_ok=True,parents=True);ranks=(release or W/'views')/'relative_quality';ranks.mkdir(exist_ok=True,parents=True)
    used=set(); report={};target={'T1':2000,'T2':2000,'T3':2000,'T4':2000,'T5':1500,'T6':1500,'T7':1000}
    with (out/(split+'.jsonl')).open('w') as f,(out/(split+'.key.jsonl')).open('w') as key,(ranks/(split+'.jsonl')).open('w') as rk:
        for task,n in target.items():
            n=round((40 if split=='valid' else n)*scale/2)*2
            accepted=[];tries=0;rs=set();gs=set();pairs=set();score=0;contr=Counter();domain=Counter();rankseen=set()
            while len(accepted)<n and tries<max(30000,n*140):
                tries+=1;items=rng.choice(strata[rng.choice(choices)]);m,w=rng.sample(items,2);k=len(accepted)
                if task=='T5':
                    if (m.a=='none')!=(k%4<2) or (m.a=='none')==(w.a=='none'):continue
                elif 'none' in (m.a,w.a):continue
                if task=='T7':
                    if m.a!=w.a or min(abs(m.q-w.q),max(m.lo-w.hi,w.lo-m.hi))<=2:continue
                elif m.a==w.a:continue
                if task=='T6' and {m.a,w.a}!={'UN','QN'}:continue
                if task=='T3' and (m.level=='continuous' or m.level!=w.level):continue
                pool=xpool[m.dom,m.a]
                if task in ('T2','T6'):
                    if abs(10*math.log10(m.e/w.e))>2:continue
                    ee=energies[m.dom,m.a];left=bisect.bisect_left(ee,max(m.e,w.e)*10**(-.2));right=bisect.bisect_right(ee,min(m.e,w.e)*10**.2)
                    if left>=right:continue
                    x=pool[rng.randrange(left,right)]
                else:
                    if task=='T5' and m.a!='none':
                        labels=[a for a in ART if xpool.get((m.dom,a))]
                        pool=xpool[m.dom,rng.choice(labels)]
                    x=rng.choice(pool)
                if x.g==m.g or x.ref==m.ref:continue
                s=baseline(m.e,w.e,x.e)
                if task in ('T2','T6') and s!=(k%2):continue
                if task=='T3' and (x.level=='continuous' or x.level==m.level):continue
                if task=='T4' and abs(10*math.log10(m.e/x.e))-abs(10*math.log10(w.e/x.e))<3:continue
                if task=='T7' and quality_margin(m,w,x)<=2:continue
                u=(tuple(sorted((m.id,w.id))),x.id)
                if u in used:continue
                used.add(u);accepted.append((m,w,x,s))
            # Release complete pairs of answer positions even for a supply-limited family.
            if len(accepted)%2:accepted.pop()
            side=[0,1]*(len(accepted)//2);rng.shuffle(side)
            for (m,w,x,s),y in zip(accepted,side):
                a,b=(w,m) if y else (m,w);i=sid('abx',task,a.id,b.id,x.id)
                put(f,dict(trial_id=i,a=a.id,b=b.id,x=x.id));put(key,dict(trial_id=i,task=task,answer=y,split=split,artifact_contrast=sorted([m.a,w.a]),source_groups=[m.g,x.g],domain=x.dom,energy_only_credit=s,energy_db=[10*math.log10(v.e) if v.e else None for v in (a,b,x)],proxy_margin=quality_margin(m,w,x) if task=='T7' else None))
                if task=='T7' and tuple(sorted((m.id,w.id))) not in rankseen:
                    rankseen.add(tuple(sorted((m.id,w.id))));better,lower=sorted((m,w),key=lambda p:-p.q)
                    put(rk,dict(id=sid('rank',better.id,lower.id),higher_proxy=better.id,lower_proxy=lower.id,reference_id=m.ref,source_group=m.g,artifact=m.a,split=split,proxy_means=[better.q,lower.q],conditional_reference_bands=[[better.lo,better.hi],[lower.lo,lower.hi]],margin=better.lo-lower.hi,target_type='mapped-poc-v2 conditional reference-domain quality proxy'))
                score+=s;rs.update((m.ref,x.ref));gs.update((m.g,x.g));pairs.update((m.id,w.id,x.id));contr['/'.join(sorted([m.a,w.a]))]+=1;domain[x.dom]+=1
            report[task]=dict(n=len(side),a_correct=sum(side),b_correct=sum(side),energy_only=score/len(side) if side else None,unique_refs=len(rs),groups=len(gs),unique_pairs=len(pairs),domains=domain,contrasts=contr,attempts=tries,ranking_pairs=len(rankseen))
    save((release or W/'audit')/('abx_'+split+'.json'),report)
if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser();cli.add_argument('--all-references',action='store_true');cli.add_argument('--scale',type=float,default=1);cli.add_argument('--destination',type=Path)
    args=cli.parse_args()
    if (args.all_references or args.scale!=1) and not args.destination:cli.error('supply a fresh destination for alternate sampling')
    if args.destination:args.destination.mkdir(parents=True,exist_ok=False)
    for split in ('train','valid'):generate(split,10**9 if args.all_references else 5000,args.scale,args.destination)

