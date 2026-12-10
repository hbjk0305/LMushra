"""Versioned extrapolation using end-segment slopes. No changes to the bounded production mapping."""
from pathlib import Path
from collections import Counter
import hashlib,json,math
import numpy as np
from select_pool import W,rank,balanced_refs,write
from evidence import cfg,read,evidence,sha
from deepmushra_data.degradations import apply_effect
from deepmushra_data.metadata import measure
from deepmushra_data.audioio import write_wav
from deepmushra_mapped.generators import local_qn
ROOT=W.parents[1];table=ROOT/'LMushra/src/deepmushra_mapped/mapping_table.json'
curves=json.loads(table.read_text())['artifacts']
TARGETS={'LP_Bad':[10,13,16,19],'SH_Bad':[16,17,18,19],'UN_Bad':[10,13,16,19],'QN_Bad':[14,16,18,19],'SH_Excellent':[81,83,85,87]}
def target(a,q):
    v=curves[a]; knots=sorted(zip(v['quality_mean'],v['x']))
    ((q0,p0),(q1,p1))=knots[:2] if q<knots[0][0] else knots[-1:-3:-1]
    assert q<knots[0][0] or q>knots[-1][0]
    slope=(q1-q0)/(p1-p0);linear=p0+(q-q0)/slope
    rule='endpoint_linear_v1'
    if a=='UN':
        p=p0*math.exp((q-q0)/(p0*slope));rule='endpoint_tangent_log_frequency_v1'
        back=q0+slope*p0*math.log(p/p0)
    else:p=linear;back=q0+slope*(p-p0)
    assert abs(back-q)<1e-8 and 0<=q<=100
    if a=='SH':assert 0<p<1
    if a in ('LP','UN'):assert 0<p<22050
    if a=='QN':assert p>=0
    return p,dict(version='tails-v1',target_status='extrapolated_proxy_unvalidated',axis=v['axis'],parameter_value=p,method=rule,calibrated_range=[knots[0][0],knots[-1][0]],endpoint_and_neighbor_qp=[[q0,p0],[q1,p1]],linear_parameter_value=linear,estimated_quality_mean=q,quality_target_source='experimental_extrapolation',human_mushra_score=None,table_sha256=sha(table),inverse_roundtrip=back)
def render(a,q,row):
    p,model=target(a,q); pid=hashlib.sha256(f"dm-tails-v1/{a}/{q}/{row['reference_id']}".encode()).hexdigest()[:24];seed=int(pid[:8],16)
    ref=row['paths'][0];assert sha(ref)==row['sha256']['reference'];x=read(ref)
    if a=='LP':params=dict(cutoff_hz=p,filter_design='butterworth',transition_hz=1500,passband_ripple_db=.5,attenuation_db=60)
    if a=='SH':params=dict(hole_probability=p,start_hz=4000,band_width_hz=500,run_frames=4,attenuation_db='zero')
    if a=='UN':params=dict(crossover_hz=p,strength=1.,smoothing_hz=500,tonal_threshold_db=12.,channel_mode='linked')
    result=local_qn(x,p,seed,cfg) if a=='QN' else apply_effect(a,x,44100,params,seed,cfg)
    y=result.audio
    if not np.isfinite(y).all() or max(abs(y).max(),abs(y-x).max())>=.999:return None,'peak'
    m=measure(x,y,44100,cfg,result.arrays,a,result.parameters)
    ok,e=evidence(a,result.parameters,x,y,m,result.arrays['selected_mask'])
    if not ok:return None,'weak_distinction_or_noop'
    dest=W/'audio'/pid;dest.mkdir(exist_ok=True)
    for name,v in [('degraded',y),('residual',y-x)]:write_wav(dest/(name+'.wav'),v,44100)
    assert np.array_equal(read(dest/'degraded.wav')-x,read(dest/'residual.wav'))
    ma=None
    if a in ('SH','UN'):
        np.savez_compressed(dest/'mask.npz',**{k:result.arrays[k] for k in ('selected_mask','times_s','frequencies_hz')})
        ma=dict(path=str(dest/'mask.npz'),sha256=sha(dest/'mask.npz'))
    new={k:row[k] for k in ('reference_id','source_group','corpus','domain','parent_sha256')}
    new.update(pair_id=pid,artifact=a,paths=[ref,str(dest/'degraded.wav')],residual_path=str(dest/'residual.wav'),sha256=dict(reference=sha(ref),degraded=sha(dest/'degraded.wav'),residual=sha(dest/'residual.wav')),parent_reference_pair_id=row['pair_id'],parent_source_offset=row['parent_offset'],parameters=result.parameters,processing_level='extrapolated',estimated_quality_mean=q,estimated_quality_category='Bad' if q<20 else 'Excellent',extrapolation=model,evidence=e,measurements=m,mask=ma,recipe_seed=seed,eligible_evidence=True,description=None,operator_evidence=result.evidence,ordinal=100000,split='train')
    return new,None
def main():
    print('mapping physical targets', {(a,q):round(target(a.split('_')[0],q)[0],4) for a,qs in TARGETS.items() for q in qs},flush=True)
    sources=[r for r in map(json.loads,(W/'work/pool.jsonl').open()) if r['supp_candidate']]
    by={r['reference_id']:r for r in sources};info={ref:(r['corpus'],r['source_group']) for ref,r in by.items()}
    used=set();rows=[];skips=Counter()
    for j in range(20):
        for cell,qs in TARGETS.items():
            a=cell.split('_')[0];q=qs[j%4]
            choices=[ref for ref in by if ref not in used]
            # Rotate corpus preference per cell and target to spread easy-to-pass examples as well.
            counts=Counter(r['corpus'] for r in rows if r['artifact']==a and r['estimated_quality_category']==cell.split('_')[1])
            groups=Counter(r['source_group'] for r in rows)
            choices.sort(key=lambda ref:(counts[by[ref]['corpus']],groups[by[ref]['source_group']],rank(cell+str(j)+ref)))
            for ref in choices:
                new,why=render(a,q,by[ref])
                if why:skips[cell+'/'+why]+=1;continue
                rows.append(new);used.add(ref);break
            else:raise RuntimeError(f'Insufficient eligible references for {cell} {q}')
        print('accepted',len(rows),flush=True)
    write(W/'work/extra.jsonl',rows)
    (W/'reports/extrapolation.json').write_text(json.dumps(dict(targets=TARGETS,rejections=skips,table_sha256=sha(table),cells={c:[target(c.split('_')[0],q)[1] for q in qs] for c,qs in TARGETS.items()}),indent=2))
if __name__=='__main__':main()
