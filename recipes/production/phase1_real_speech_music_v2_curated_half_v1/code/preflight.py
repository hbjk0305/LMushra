"""Check release arithmetic, eligibility, exact identities and deterministic sampling."""
from deliver import *
def main():
 c=connect(); identity=[];refs=set();orig=json.loads((W/'work/prepared.json').read_text())['changed']
 for (data,) in c.execute('select record from identities'):
  r=json.loads(data);ref=r['reference_id'];assert ref not in refs and r['split']=='train'
  x,y=r['audios'];assert x==y and os.path.isfile(x) and Path(x).stem==ref and r['relative_residual_energy']==0 and r['residual']=={'kind':'virtual_zero','samples':441000,'sample_rate':44100,'channels':1,'dtype':'float64'}
  refs.add(ref);identity.append(r['pair_id'])
 assert len(identity)==25872
 counts=Counter()
 for a,corpus,lev,q,n in c.execute('select a,corpus,lev,cast(quality/20 as integer),count(*) from candidates group by 1,2,3,4'):counts[a,corpus,lev,q]=n
 targets=allocations(counts)
 assert all(sum(v for k,v in targets.items() if k[0]==a)==QUOTA for a in ART) and all(n<=counts[k] for k,n in targets.items())
 mock=[f'fixture{i}' for i in range(423144)]
 a=epoch_ids(mock,identity,0);b=epoch_ids(mock,identity,1)
 assert a==epoch_ids(mock,identity,0) and a!=b and len(set(a))==449016 and len(a)==470160
 assert Counter(Counter(a).values())=={1:427872,2:21144}
 save(W/'reports/preflight.json',dict(unique_inputs=sum(orig.values())+len(identity),original_changed=orig,identities_verified=len(identity),strata=len(targets),planned_unique=449016,planned_exposures=470160,rotation_test=True))
if __name__=='__main__':main()
