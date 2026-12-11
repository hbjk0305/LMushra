"""Pair-specific acoustic measurements and strict caption eligibility, without listener labels."""
import hashlib,json
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.ndimage import maximum_filter1d
import sys
from select_pool import W
sys.path.insert(0,str(W.parents[1]/'LMushra/src'))
from deepmushra_data.stft import analyze,STFTConfig
cfg=STFTConfig(2048,512)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):
    x,sr=sf.read(path,always_2d=True)
    assert x.shape==(441000,1) and sr==44100 and np.isfinite(x).all() and np.abs(x).max()<1.00000001
    return x
def ratio(a,b):
    return float(10*np.log10(max(a,1e-30)/max(b,1e-30)))
def evidence(a,p,x,y,m,mask=None):
    e={}; d=y-x; R=float(np.sum(x*x));e['relative_residual_energy']=float(np.sum(d*d)/R)
    if a=='none':
        assert np.array_equal(x,y)
        return True,dict(exact_identical=True,relative_residual_energy=0.)
    if e['relative_residual_energy']<=1e-10:return False,e
    if a in ('LP','SH'):
        f,t,z=analyze(x,44100,cfg);X=abs(z[:,:,0])**2;_,_,z=analyze(y,44100,cfg);Y=abs(z[:,:,0])**2
        active=X>max(X.max()*1e-8,1e-30)
        if a=='LP':
            high=f>=p['cutoff_hz']+p['transition_hz'];low=f<p['cutoff_hz']*.85
            si=active&high;lo=active&low
            e.update(high_energy_fraction=float(X[si].sum()/X.sum()),upper_change_db=ratio(Y[si].sum(),X[si].sum()),lower_change_db=ratio(Y[lo].sum(),X[lo].sum()))
            return e['high_energy_fraction']>2e-5 and e['upper_change_db'] < -8 and abs(e['lower_change_db'])<.45,e
        mask=mask[:,:,0];assert mask.shape==X.shape
        n=int(np.ceil(p['band_width_hz']/(f[1]-f[0])))
        s=mask & active;adj=(maximum_filter1d(mask.astype('u1'),2*n+1,axis=1,mode='constant')>0)&~mask&active&(f>=p['start_hz'])
        if min(s.sum(),adj.sum())<24:return False,e
        e.update(selected_fraction=float(mask[:,f>=p['start_hz']].mean()),selected_reference_energy_share=float(X[s].sum()/X.sum()),neighbor_reference_energy_share=float(X[adj].sum()/X.sum()),selected_change_db=ratio(Y[s].sum(),X[s].sum()),retained_neighbor_change_db=ratio(Y[adj].sum(),X[adj].sum()))
        return e['selected_reference_energy_share']>1e-5 and e['neighbor_reference_energy_share']>1e-5 and e['selected_change_db']<-4 and e['retained_neighbor_change_db']-e['selected_change_db']>5 and e['retained_neighbor_change_db']>-4,e
    if a=='UN':
        bef=m.get('reference_tonal_peak_mean_contrast_db_before');aft=m.get('reference_tonal_peak_mean_contrast_db_after')
        if bef is None or aft is None:return False,e
        e.update(tonal_peak_contrast_before_db=bef,tonal_peak_contrast_after_db=aft,peak_contrast_loss_db=bef-aft,selected_tf_fraction=m.get('affected_tf_ratio'),operator='tonal_replacement')
        return bef-aft>2.0 and e['relative_residual_energy']>1e-7,e
    rms=lambda v:np.sqrt(np.mean(v.reshape(-1,4410)**2,axis=1))
    u,v=rms(x),rms(d)
    corr=float(np.corrcoef(u,v)[0,1]) if min(u.std(),v.std())>1e-13 else 0.
    e.update(added_noise_snr_db=ratio(R,float((d*d).sum())),local_rms_correlation=corr,noise_ref_psd_cosine=m.get('smoothed_noise_reference_psd_cosine'),operator='signal_shaped_addition')
    return abs(p['snr_db']-e['added_noise_snr_db'])<.05 and (e['noise_ref_psd_cosine'] or 0)>.90 and corr>.70,e
def check(row):
    a=row['artifact'];x=read(row['paths'][0]);y=read(row['paths'][1]) if a!='none' else x
    if a!='none':
        assert sha(row['paths'][0])==row['sha256']['reference'] and sha(row['paths'][1])==row['sha256']['degraded']
    mask=None
    if a=='SH':
        z=row['mask']; assert sha(z['path'])==z['sha256']
        with np.load(z['path']) as fi:
            mask=fi['selected_mask']
            assert np.allclose(fi['frequencies_hz'],np.fft.rfftfreq(cfg.n_fft,1/44100))
    good,e=evidence(a,row['parameters'],x,y,row['measurements'],mask)
    return dict(row,eligible_evidence=bool(good),evidence=e)
def main():
    from concurrent.futures import ProcessPoolExecutor
    from collections import Counter
    pool=[json.loads(s) for s in (W/'work/pool.jsonl').open()]
    # Every changed candidate gets evaluated. Only a capped number of identities is needed.
    ids=[r for r in pool if r['artifact']=='none']
    from select_pool import balanced_refs
    info={r['reference_id']:(r['corpus'],r['source_group']) for r in ids}
    by={r['reference_id']:r for r in ids};ids=[by[x] for x in balanced_refs(by,info)[:310]]
    rows=[r for r in pool if not r['supp_candidate'] and r['artifact']!='none']+ids
    count=Counter()
    with (W/'work/evidence.jsonl').open('w') as out, ProcessPoolExecutor(5) as ex:
        for obj in ex.map(check,rows,chunksize=4):
            count[obj['artifact'],obj['eligible_evidence']]+=1
            out.write(json.dumps(obj,allow_nan=False)+'\n')
    print(count,flush=True)
if __name__=='__main__':main()
