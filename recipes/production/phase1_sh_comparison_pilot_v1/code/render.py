from common import *
import argparse,sys
import soundfile as sf
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import maximum_filter1d
sys.path.insert(0,str(PROJECT/'LMushra/src'))
from deepmushra_data.degradations import apply_effect,_bands
from deepmushra_data.stft import STFTConfig,analyze,synthesize
GRID=STFTConfig(2048,512);SR=44100;PVAL=(.1,.3,.7)
def waveform(path):
    a,sr=sf.read(path,always_2d=True)
    assert sr==SR and a.shape==(441000,1) and np.isfinite(a).all() and abs(a).max()<1
    return a
def save(path,a):
    tmp=path.with_suffix('.partial');sf.write(tmp,a,SR,subtype='FLOAT',format='WAV');tmp.replace(path)
    out=waveform(path);assert np.array_equal(out,a.astype('f4'));return out
def mask_for(f,t,seed,p,start):
    rng=np.random.default_rng(seed);m=np.zeros((len(t),len(f)),bool)
    for bins in _bands(f,1000,500):
        u=rng.random((len(t)+3)//4);m[:,bins]=np.repeat(u<p,4)[:len(t),None]
    m[:,f<start]=False
    return m
def sh_evidence(f,ref,out,m,start):
    X=np.abs(ref[...,0])**2;Y=np.abs(out[...,0])**2
    active=X>max(X.max()*1e-8,1e-30)
    adj=maximum_filter1d(m.astype('u1'),2*int(np.ceil(500/(f[1]-f[0])))+1,axis=1,mode='constant').astype(bool)&~m
    def contrast(lo,hi):
        ok=active&((f>=lo)&(f<hi));s=ok&m;n=ok&adj
        return dict(selected_db=db(Y[s].sum(),X[s].sum()),neighbor_db=db(Y[n].sum(),X[n].sum()),selected_share=float(X[s].sum()/X.sum()),neighbor_share=float(X[n].sum()/X.sum()),selected_n=int(s.sum()),neighbor_n=int(n.sum()))
    core=contrast(start,14000)
    moving=0
    for bins in _bands(f,start,500):
        if f[bins[-1]]>=14000:break
        # Count bands with reference-bearing frames in both states and a measured between-state contrast.
        a=X[:,bins].sum(1);b=Y[:,bins].sum(1);on=m[:,bins[0]];ok=a>max(a.max()*.0001,X.max()*1e-7)
        sel=ok&on;ret=ok&~on
        if min(sel.sum(),ret.sum())>=5 and db(b[ret].sum(),a[ret].sum())-db(b[sel].sum(),a[sel].sum())>=5:moving+=1
    def supported(e):
        return min(e['selected_share'],e['neighbor_share'])>1e-5 and min(e['selected_n'],e['neighbor_n'])>=24 and e['selected_db'] < -4 and e['neighbor_db']>-4 and e['neighbor_db']-e['selected_db']>5
    middle=contrast(1000,4000) if start==1000 else None
    return dict(core=core,mid=middle,changing_active_bands=moving,selected_fraction=float(m[:,f>=start].mean()),mid_supported=bool(middle and supported(middle)),passed=bool(supported(core) and moving>=2 and (start!=1000 or supported(middle))))
def procedure(args):
    i,source=args;ref=source['reference_id'];split=source['split'];a0=source['source_path'];assert sha(a0)==ref
    x=waveform(a0);f,t,z=analyze(x,SR,GRID)
    assert np.allclose(synthesize(z,SR,len(x),GRID),x,rtol=0,atol=1e-12)
    folder=ROOT/'audio'/split/ref[:16];folder.mkdir(parents=True,exist_ok=True)
    maskdir=ROOT/'masks'/split/ref[:16];maskdir.mkdir(parents=True,exist_ok=True)
    spectra={0:z};arrays={0:x};paths={0:a0};items=[]
    def make(a,tag,ab,ev,par,**kw):
        return dict(source,artifact=a,condition=tag,pair_id=digest((ref,tag,par))[:24],paths=list(map(str,ab)),evidence=ev,parameters=par,estimated_quality_mean=100 if a=='none' else None,human_mushra_score=None,perceived_severity=None,quality_target_source='digital_identity' if a=='none' else 'unmapped_for_this_pilot',**kw)
    for lp in (0,15000,16000):
        if lp:
            eff=apply_effect('LP',x,SR,dict(cutoff_hz=lp),0,GRID)
            path=folder/(digest(('lp',ref,lp))[:24]+'.wav')
            out=save(path,eff.audio);paths[lp]=str(path);arrays[lp]=out
            spectra[lp]=analyze(out,SR,GRID)[2];X=abs(z[...,0])**2;Y=abs(spectra[lp][...,0])**2
            active=X>X.max()*1e-8;hi=active&(f>=lp+1500);lo=active&(f<lp*.85)
            share=float(X[hi].sum()/X.sum());upper=db(Y[hi].sum(),X[hi].sum());lower=db(Y[lo].sum(),X[lo].sum())
            ev=dict(high_energy_fraction=share,upper_db=upper,lower_db=lower,passed=share>2e-5 and upper< -8 and abs(lower)<.45)
            items.append(make('LP','lp_only',[a0,path],ev,eff.parameters,background_hz=0))
        items.append(make('none','identity',[paths[lp],paths[lp]],dict(exact=True,passed=True),dict(background_hz=lp),background_hz=lp))
    cond={}
    if split=='valid':
        for k,p in enumerate(PVAL):
            for st in (1000,4000):
                for lp in (0,15000,16000):cond[(k,p,st,lp)]=[]
    else:
        for ai,arm in enumerate(ARMS):
            for slot in range(4):
                st=1000 if arm in ('lower_start','combined') and slot%2 else 4000
                lp=(15000 if (i+slot)%2==0 else 16000) if arm in ('lp_background','combined') and slot>=2 else 0
                cond.setdefault((slot,PVAL[(i+slot)%3],st,lp),[]).append(arm)
    for (slot,p,st,lp),arms in cond.items():
        seed=int(digest((ref,slot if split=='train' else 'valid'))[:16],16)
        m=mask_for(f,t,seed,p,st)
        maskpath=maskdir/(digest((seed,p,st))[:24]+'.npz')
        if not maskpath.exists():np.savez_compressed(maskpath,packed=np.packbits(m,axis=1),shape=np.array(m.shape))
        spec=spectra[lp];y=synthesize(spec*(~m)[...,None],SR,len(x),GRID)
        path=folder/(digest(('sh',ref,slot,p,st,lp))[:24]+'.wav')
        out=save(path,y);assert not np.array_equal(arrays[lp],out)
        post=analyze(out,SR,GRID)[2];ev=sh_evidence(f,spec,post,m,st)
        ev['relative_residual_energy']=float(np.sum((out-arrays[lp])**2)/np.sum(arrays[lp]**2))
        ev['passed']=ev['passed'] and ev['relative_residual_energy']>1e-10
        par=dict(start_hz=st,band_width_hz=500,run_frames=4,attenuation_db='zero',hole_probability=p,seed=seed,background_hz=lp)
        items.append(make('SH','sh_shared_lp' if lp else 'sh_only',[paths[lp],path],ev,par,slot=slot,arms=arms,background_hz=lp,mask_path=str(maskpath),mask_sha256=sha(maskpath)))
    return items
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    sources=list(rows(ROOT/'work/references.jsonl'));jobs=list(enumerate(sources))
    if args.smoke:jobs=[jobs[0],jobs[-1]]
    out=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for items in pool.map(procedure,jobs):out.extend(items)
    write(ROOT/'work'/('smoke.jsonl' if args.smoke else 'rendered.jsonl'),out)
    print('Rendered',len(out),'logical cases across',len(jobs),'clips',flush=True)
