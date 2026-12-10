from shared import *
from itertools import groupby
def main():
    c=db(); tally=Counter();attempts=Counter();ranges={};gcounts=Counter();seen=Counter();t=time.monotonic()
    with (W/'manifests/base_audio_index.jsonl').open('rb') as base,(W/'manifests/counterfactual_groups.jsonl').open('w') as out,(W/'manifests/energy_matches.jsonl').open('w') as matches:
        qry='select p.ref,p.off,r.g,r.split from p join refs r using(ref) where r.ok=1 order by p.ref,p.id'
        for ref,rs in groupby(c.execute(qry),key=lambda r:r[0]):
            variants=[];bins={};families=defaultdict(list)
            for _,off,g,split in rs:
                b=readat(base,off);a=b['artifact'];k=b['calibration'];axis=k['parameter_axis'];value=k['parameter_value'];mn,mx=k['supported_parameter_range'];strength=(value-mn)/(mx-mn)
                if a!='SH':strength=1-strength
                tier='weak' if strength<=.25 else ('stronger' if strength>=.75 else 'middle')
                i=b['pair_id'];bins[a+'_'+tier]=True;e=b['relative_residual_energy'];families[a].append((10*math.log10(e),i))
                variants.append(dict(pair_id=i,artifact=a,operator=b['operator'],parameters=b['parameters'],nominal_level=b['level'],axis_tier=tier,relative_residual_energy=e,quality_proxy=k['estimated_quality_mean'],conditional_band=k['conditional_reference_listener_weight_95_band'],mapping_id=k['mapping_id'],support=k['support_status'],affected_tf_ratio=b['measurements']['affected_tf_ratio'],measured_changed_tf_ratio=b['measurements']['measured_changed_tf_ratio'],base_byte_offset=off))
                ranges[a]=(mn,mx)
            keys=[]
            for a in ('QN','LP','SH'):
                if not families['UN'] or not families[a]:continue
                delta,u,v=min((abs(e-f),u,v) for e,u in families['UN'] for f,v in families[a])
                attempts[split+'|'+a]+=1
                if delta>2:continue
                m=sid('energy',u,v);keys.append(m);tally[split+'|'+a]+=1
                put(matches,dict(id=m,reference_id=ref,source_group=g,split=split,pair_ids=[u,v],contrast='UN/'+a,delta_db=delta,tolerance_db=2))
            put(out,dict(group_id=sid('group',ref),reference_id=ref,source_group=g,split=split,identity_pair_id=sid('identity-v2',ref),variants=variants,missing=[a+'_'+k for a in ART for k in ('weak','stronger') if a+'_'+k not in bins],energy_match_ids=keys,extension_lookup='manifests/targeted_audio.jsonl keyed by reference_id'))
            gcounts[split]+=1;seen[str(len([a for a in ART if families[a]]))]+=1
    save('audit/groups.json',dict(groups=gcounts,distinct_artifacts_per_group=seen,matched=tally,attempted_same_ref=attempts,ranges=ranges,seconds=time.monotonic()-t))
if __name__=='__main__':main()

