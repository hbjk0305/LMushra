from common import *
from score import GOLD,BY_ID,metric,differences,read_predictions
from render import waveform,apply_effect,SR,GRID,analyze,synthesize,mask_for
import tempfile
from collections import Counter
def must_fail(func):
    try:func()
    except (AssertionError,KeyError):return
    raise AssertionError('Expected a join/contract failure')
def main():
    with tempfile.TemporaryDirectory(dir=ROOT/'work') as td:
        path=Path(td)/'software-fixture.jsonl'
        def make(m):return dict(audios=m['paths'],response=dict(degradation_type=m['artifact'],description='Software fixture.'))
        r=[make(m) for m in reversed(GOLD)]
        write(path,r);pred=read_predictions(path)
        assert metric(GOLD,pred)['accuracy']==1
        assert all(x['candidate_minus_baseline']==0 for x in differences(pred,pred).values())
        write(path,r[:-1]);must_fail(lambda:read_predictions(path))
        write(path,r+[r[0]]);must_fail(lambda:read_predictions(path))
        write(path,[dict(r[0],pair_id=GOLD[0]['pair_id'])]+r[1:]);must_fail(lambda:read_predictions(path))
        write(path,[dict(r[0],response='bad JSON')]+r[1:]);assert metric(GOLD,read_predictions(path))['invalid']==1
    rendered=list(rows(ROOT/'work/rendered.jsonl'));seen=set();n=0
    for j in rendered:
        if j['artifact']=='SH':
            p=j['parameters'];k=(j['split'],p['start_hz'],p['hole_probability'],p['background_hz'])
        elif j['artifact']=='LP':k=(j['split'],'LP',j['parameters']['cutoff_hz'])
        else:continue
        if k in seen:continue
        seen.add(k);x,y=map(waveform,j['paths'])
        if j['artifact']=='SH':
            f,t,z=analyze(x,SR,GRID);expected_mask=mask_for(f,t,p['seed'],p['hole_probability'],p['start_hz'])
            with np.load(j['mask_path']) as nm: mask=np.unpackbits(nm['packed'],axis=1,count=len(f)).astype(bool)
            assert np.array_equal(mask,expected_mask)
            target=synthesize(z*(~mask)[...,None],SR,len(x),GRID)
        else:target=apply_effect('LP',x,SR,j['parameters'],0,GRID).audio
        assert np.array_equal(target.astype('f4'),y);n+=1
    controls=list(rows(ROOT/'release/valid.lp_sh_energy_controls.jsonl'))
    for m in controls:
        a=BY_ID[m['lp_pair_id']];b=BY_ID[m['sh_pair_id']]
        assert a['artifact']=='LP' and b['artifact']=='SH' and a['corpus']==b['corpus'] and a['reference_id']!=b['reference_id'] and m['absolute_difference_db']<=1
    for k in ('sh_pair_id','lp_pair_id'):assert len(set(m[k] for m in controls))==len(controls)
    receipt=dict(scorer_contract_cases=6,bit_exact_render_conditions=n,within_1db_controls=len(controls),all_passed=True)
    (ROOT/'reports/selftest.json').write_text(json.dumps(receipt,indent=2));print(receipt)
if __name__=='__main__':main()
