from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json, csv
import numpy as np
import soundfile as sf
from deepmushra_data.stft import STFTConfig, analyze, synthesize
from deepmushra_data.degradations import apply_effect,_bands
grid=STFTConfig()
def db(a,b): return float(10*np.log10(max(float(a),1e-30)/max(float(b),1e-30)))
def study(j):
    x,sr=sf.read(j['path'],always_2d=True)
    assert (sr,x.shape)==(44100,(441000,1))
    seed=int(j['reference_id'][:16],16)
    f,t,ref=analyze(x,sr,grid)
    np.testing.assert_allclose(synthesize(ref,sr,len(x),grid),x,atol=1e-12)
    ref=ref[...,0]; mag=np.abs(ref);total=np.sum(mag**2)
    z={0:ref};rows=[];delta={}
    bands=[(1000,4000),(4000,14000),(12000,15000),(17000,20000)]
    energy=lambda m,lo,hi:np.sum(m[:,(f>=lo)&(f<hi)]**2)
    base_energy=[energy(mag,*b) for b in bands]
    def row(start,p,lp,y):
        d=dict(corpus=j['corpus'],reference_id=j['reference_id'],start=start,p=p,lp=lp,ref_tail_share=db(base_energy[-1],total))
        for (lo,hi),orig in zip(bands,base_energy): d[f'db_{lo}_{hi}']=db(energy(y,lo,hi),orig)
        return d
    for lp in (0,15000,16000):
        if lp:
            fil=apply_effect('LP',x,sr,{'cutoff_hz':lp},0,grid).audio
            z[lp]=analyze(fil,sr,grid)[2][...,0]
        rows.append(row(0,0,lp,np.abs(z[lp])))
    rng=np.random.default_rng(seed)
    random=np.ones(ref.shape)
    for bins in _bands(f,1000,500): random[:,bins]=np.repeat(rng.random((len(t)+3)//4),4)[:len(t),None]
    for start in (1000,4000):
        for p in (.1,.3,.7):
            selected=(random<p)&(f[None,:]>=start)
            region=(f>=start)&(f<14000)
            # Unselected frequency neighbors immediately outside selected frequency runs.
            neighbors=(np.roll(selected,1,axis=1)|np.roll(selected,-1,axis=1))&~selected
            for lp in (0,15000,16000):
                inp=z[lp]; rendered=synthesize((inp*(~selected))[...,None],sr,len(x),grid)
                assert rendered.shape==x.shape and np.isfinite(rendered).all()
                if lp==0 and start==1000 and p==.3:
                    expected=apply_effect('SH',x,sr,dict(start_hz=start,hole_probability=p,attenuation_db='zero'),seed,grid)
                    np.testing.assert_array_equal(selected,expected.arrays['selected_mask'][...,0])
                    np.testing.assert_allclose(rendered,expected.audio,rtol=0,atol=1e-14)
                y=np.abs(analyze(rendered,sr,grid)[2][...,0]); bmag=np.abs(inp)
                pure_key=(start,p)
                if lp==0:delta[pure_key]=y
                d=row(start,p,lp,y)
                for key,m in [('selected',selected),('adjacent',neighbors)]:
                    m=m&region
                    d[key+'_db']=db(np.sum(y[m]**2),np.sum(bmag[m]**2))
                d['SH_increment']=np.sum((y-bmag)**2)/total
                if lp:
                    d['LP_increment']=np.sum((y-delta[pure_key])**2)/total
                    d['SH_to_LP_db']=db(d['SH_increment'],d['LP_increment'])
                rows.append(d)
    return rows
if __name__=='__main__':
    refs=json.loads(Path('references.json').read_text());out=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for rows in pool.map(study,refs):out.extend(rows)
    fields=list(dict.fromkeys(k for r in out for k in r))
    with open('factorial.csv','w') as fp:
        w=csv.DictWriter(fp,fieldnames=fields);w.writeheader();w.writerows(out)
    print(len(out),'conditions;',len(refs),'references')
