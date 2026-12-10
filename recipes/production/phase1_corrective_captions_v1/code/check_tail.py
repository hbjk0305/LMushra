"""Independent mathematical and DSP checks at endpoints and outside the frozen calibration."""
import json,math
import numpy as np
from extend import TARGETS,target,curves,cfg,W,local_qn,apply_effect,sha,table
from evidence import read
from deepmushra_mapped.generators import generate_effect
from deepmushra_mapped.mapping import estimate_quality
from select_pool import lines
def main():
    data=list(lines(W/'work/extra.jsonl'));tested=[];examples=[]
    for cell,qs in TARGETS.items():
        a=cell.split('_')[0];r=next(x for x in data if x['artifact']==a and x['estimated_quality_category']==cell.split('_')[1])
        x=read(r['paths'][0]); seed=r['recipe_seed'];args=r['parameters'];key={'LP':'cutoff_hz','SH':'hole_probability','UN':'crossover_hz','QN':'snr_db'}[a]
        def raw(p):
            return (local_qn(x,p,seed,cfg) if a=='QN' else apply_effect(a,x,44100,dict(args,**{key:p}),seed,cfg)).audio
        for q in qs:
            p,policy=target(a,q);assert abs(policy['inverse_roundtrip']-q)<1e-8
            assert estimate_quality(a,p)['estimated_quality_mean'] is None
            if a=='UN':assert policy['linear_parameter_value']<0<p
            tested.append((cell,q,p))
        p=r['extrapolation']['parameter_value']
        assert np.array_equal(raw(p),read(r['paths'][1]))
        p0=r['extrapolation']['endpoint_and_neighbor_qp'][0][1]
        y,_=generate_effect(a,x,seed,parameter=p0)
        assert np.array_equal(raw(p0),y.audio)
        examples.append({'cell':cell,'pair':r['pair_id'],'bit_exact_regeneration':True,'original_bounded_generator_agrees_at_endpoint':True})
    assert len(data)==len({r['pair_id'] for r in data})==100
    assert len({r['reference_id'] for r in data})==100
    (W/'reports/extrapolation_tests.json').write_text(json.dumps({'verified_target_settings':tested,'control_examples':examples,'unmodified_calibrator_returns_null_outside_support':True,'count':100,'mapping_table_sha256':sha(table)},indent=2)+'\n')
    print('Passed 20 target roundtrips, 20 original-estimator exclusions, 5 endpoint comparisons and 5 new-WAV deterministic regenerations.')
if __name__=='__main__':main()
