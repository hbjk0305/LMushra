from shared import *
from deepmushra_data.audioio import write_wav
from deepmushra_mapped.generators import local_qn
from deepmushra_data.stft import STFTConfig
from sample import stream
import itertools, tempfile
import numpy as np,soundfile as sf
from scipy import signal
def render(x,kind,e,seed):
    if kind=='gain_change':
        g=1-math.sqrt(e)
        if not 0<g<1:raise ValueError('unusable attenuation')
        return x*g,dict(amplitude_gain=g,gain_db=20*math.log10(g)), 'scalar_gain/v1'
    if kind=='QN':
        snr=-10*math.log10(e)
        a=local_qn(x[:,None],snr,seed,STFTConfig(2048,512))
        return a.audio[:,0],a.parameters,'local_qn/mapped-poc-1-energy-control'
    cutoff=[8000,11500,15000][seed%3]
    # Minimum-phase conversion of a windowed low-pass prototype preserves causal support.
    prototype=signal.firwin(255,cutoff,fs=44100,window=('kaiser',8))
    taps=signal.minimum_phase(prototype,method='homomorphic');taps/=sum(taps)
    f,h=signal.freqz(taps,worN=8192,fs=44100)
    return signal.lfilter(taps,[1.],x),dict(prototype_cutoff_hz=cutoff,prototype_taps=255,kaiser_beta=8,taps=len(taps),stopband_max_db=float(20*np.log10(np.abs(h[f>=cutoff+1600]).max())),phase='causal minimum-phase FIR, uncompensated',coefficient_sha256=hashlib.sha256(taps.astype('<f8').tobytes()).hexdigest()),'minimum_phase_fir/v1'
def store_pair(path,x,y):
    if not (x.shape==y.shape==(441000,) and np.isfinite(y).all() and max(abs(y))<1 and energy(x,y)>=1e-12):raise ValueError('invalid render')
    path.mkdir(exist_ok=True,parents=True)
    for name,z in [('processed',y),('residual',y-x)]:
        fl=path/(name+'.wav')
        if not fl.exists():write_wav(fl,z,44100)
        check,sr=sf.read(fl,dtype='float64')
        assert sr==44100 and np.array_equal(check,z) and sf.info(fl).subtype=='DOUBLE'
def smoke():
    t=time.monotonic();x=np.sin(np.arange(441000)*.9)*.1
    with tempfile.TemporaryDirectory(dir=W/'audio') as td:
        for kind in ('gain_change','LP','QN'):
            y,p,op=render(x,kind,.001,2);store_pair(Path(td)/kind,x,y)
            if kind!='LP':assert math.isclose(energy(x,y),.001,rel_tol=1e-8)
    return time.monotonic()-t
def main():
    smoke_seconds=smoke();c=db();start=time.monotonic();cpu=time.process_time();records=[];skips=Counter()
    for split,n_gain,n_alt,n_qn in [('train',80,16,0),('valid',12,8,8)]:
        eligible=list(c.execute("select r.ref,r.g,r.corpus,r.domain,min(r.path) from refs r join p using(ref) where r.ok and r.split=? and p.a='UN' group by r.ref order by r.ref",(split,)))
        paths={r[0]:r for r in eligible};gen=stream([(ref,g,cor,(dom,)) for ref,g,cor,dom,path in eligible],random.Random(str(SEED)+split+'extension'))
        counts=Counter()
        for ref in itertools.islice(gen,len(eligible)):
            _,g,cor,dom,path=paths[ref]; i,e=c.execute("select id,e from p where ref=? and a='UN' order by case lev when 'Q5' then 0 when 'Q4' then 1 else 2 end,id limit 1",(ref,)).fetchone()
            x,sr=sf.read(path);assert sr==44100 and x.shape==(441000,) and digest(path)==ref and np.any(x)
            for kind,limit in [('gain_change',n_gain),('LP',n_alt),('QN',n_qn)]:
                if counts[kind]>=limit:continue
                pid=sid('extension-v1',kind,ref,i);seed=int(pid[:8],16);y,p,op=render(x,kind,e,seed);en=energy(x,y)
                if en<1e-12 or not np.any(y.astype('f4')!=x.astype('f4')):skips[kind]+=1;continue
                dest=W/'audio'/pid;store_pair(dest,x,y)
                if kind!='LP':assert math.isclose(en,e,rel_tol=1e-7)
                counts[kind]+=1
                records.append(dict(pair_id=pid,artifact=kind,operator=op,parameters=p,seed=seed,reference_id=ref,source_group=g,domain=dom,corpus=cor,split=split,audios=[path,str(dest/'processed.wav')],residual=str(dest/'residual.wav'),sha256={role:digest(dest/(role+'.wav')) for role in ('processed','residual')},relative_residual_energy=en,target_UN_pair_id=i if kind!='LP' else None,target_relative_residual_energy=e if kind!='LP' else None,fp32_relative_energy=energy(x.astype('f4').astype('f8'),y.astype('f4').astype('f8')),quality_proxy=None,estimated_severity=None,perceived_severity=None,clipped_samples=int(np.sum(abs(y)>=1)),peak=float(abs(y).max()),transfer_status='uncalibrated_diagnostic'))
            if counts['gain_change']==n_gain and counts['LP']==n_alt and counts['QN']==n_qn:break
    with (W/'manifests/targeted_audio.jsonl').open('w') as f:
        for r in records:put(f,r)
    save('audit/rendering.json',dict(counts=Counter(r['split']+'|'+r['artifact'] for r in records),skipped=skips,production_wav_count=len(records)*2,bytes=sum(x.stat().st_size for x in (W/'audio').glob('*/*.wav')),smoke_seconds=smoke_seconds,wall_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu,quality_mapping_applied=False))
if __name__=='__main__':main()

