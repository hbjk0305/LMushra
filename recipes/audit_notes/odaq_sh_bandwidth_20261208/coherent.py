"""Exploratory aligned linear reference transfer to separate removed detail from replacement energy."""
import json,hashlib
from pathlib import Path
import numpy as np,soundfile as sf
from scipy import signal
P=Path('/data/tingyup2/projects/AudioLM/LMushra/data/external/odaq_collection_audit/release')
rows=json.load(open('measurements.json'))
def db(a,b):return 10*np.log10(max(float(a),1e-30)/max(float(b),1e-30))
for row in rows:
    x,sr=sf.read(P/row['reference'],always_2d=True);y,_=sf.read(P/row['path'],always_2d=True)
    # Estimate constant lag from the channel with most reference energy.
    ch=int(np.argmax((x*x).sum(axis=0))); a=x[:,ch];b=y[:,ch]
    corr=signal.correlate(b,a,mode='full',method='fft'); off=len(a)-1;lim=4096
    lag=int(np.argmax(np.abs(corr[off-lim:off+lim+1]))-lim)
    if lag>0:x=x[:-lag];y=y[lag:]
    elif lag<0:x=x[-lag:];y=y[:lag]
    opts=dict(fs=sr,window='hann',nperseg=4096,noverlap=2048,detrend=False,axis=0)
    f,xx=signal.welch(x,**opts);_,yy=signal.welch(y,**opts);_,xy=signal.csd(x,y,**opts)
    coh=(np.abs(xy)**2/np.maximum(xx,1e-30))
    def band(lo,hi):
        m=(f>=lo)&(f<hi);return round(db(coh[m].sum(),xx[m].sum()),2),round(db(coh[m].sum(),yy[m].sum()),2)
    row.update(lag=lag,linear_control=band(1000,4000),linear_base=band(12000,15000),linear_tail=band(17000,20000),linear_profile=[band(lo,lo+500)[0] for lo in range(14000,20000,500)])
Path('coherent_measurements.json').write_text(json.dumps(rows,indent=1))
for row in rows:
    if row['group']=='2024-icassp/SH' and 'SH10' in row['path']: print(Path(row['path']).parent.name,row['lag'],row['linear_control'],row['linear_base'],row['linear_tail'],row['linear_profile'])
