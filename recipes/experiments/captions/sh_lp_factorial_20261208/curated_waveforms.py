from pathlib import Path
import json
from concurrent.futures import ProcessPoolExecutor
from scipy import signal
import numpy as np,soundfile as sf
P=Path('/scratch/tingyup2/projects/AudioLM/production/phase1_corrective_captions_v1/release')
def measure(j):
    spectra=[]
    for path in j['paths']:
        a,sr=sf.read(path,dtype='float32');assert a.shape==(441000,) and sr==44100
        f,z=signal.welch(a,fs=sr,nperseg=4096,noverlap=2048,detrend=False);spectra.append(z.astype(float))
    x,y=spectra
    def ratio(lo,hi):
        mask=(f>=lo)&(f<hi)
        return float(10*np.log10(max(y[mask].sum(),1e-30)/max(x[mask].sum(),1e-30)))
    r=dict(id=j['pair_id'],split=j['part'],a=j['artifact'],low=ratio(1000,4000),base=ratio(12000,15000),tail=ratio(17000,20000),tail_share=float(10*np.log10(x[(f>=17000)&(f<20000)].sum()/x.sum())),p=j['parameters'].get('hole_probability'),lp=j['parameters'].get('cutoff_hz'))
    if r['a']=='SH':r['contrast']=j['evidence']['selected_change_db']-j['evidence']['retained_neighbor_change_db']
    return r
if __name__=='__main__':
    items=[]
    for part in ('main','supplement'):
        for line in open(P/(part+'.metadata.jsonl')):
            j=json.loads(line)
            if j['artifact'] in ('SH','LP'):items.append(dict(j,part=part))
    with ProcessPoolExecutor(max_workers=4) as pool: result=list(pool.map(measure,items,chunksize=6))
    Path('curated_waveforms.json').write_text(json.dumps(result))
    for a in ('SH','LP'):
        v=[j for j in result if j['a']==a];inf=[j for j in v if j['tail_share']>=-60]
        print(a,len(v),len(inf),sum(j['tail']-j['base']<=-20 for j in inf),np.median([j['low'] for j in v]),np.median([j['contrast'] for j in v if 'contrast' in j]) if a=='SH' else '')
