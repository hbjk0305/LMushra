from pathlib import Path
from collections import Counter
import re, hashlib, json, csv
import soundfile as sf
import numpy as np
from scipy.signal import welch
p=Path('/data/tingyup2/projects/AudioLM/LMushra/data/external/odaq_collection_audit')
release=p/'release'
main={x['target']:x for x in json.loads((p/'sources/pair_inventory.json').read_text()) if x['method'] in ('SH','SHLR','SHMS','SHmix') and not(x['is_anchor'] or x['is_reference'])}
results=[]
def db(x,y): return float(10*np.log10(max(x,1e-30)/max(y,1e-30)))
def psd(path):
    x,sr=sf.read(path,always_2d=True,dtype='float32')
    f,z=welch(x,fs=sr,nperseg=4096,noverlap=2048,axis=0,detrend=False)
    return f,z.astype(float).sum(axis=1),x.shape,sr,hashlib.sha256(x.tobytes()).hexdigest()
for target in sorted(release.rglob('*.wav')):
    if not re.search(r'(^|_)SH\d+',target.name,re.I): continue
    rel=str(target.relative_to(release))
    if rel in main: ref=release/main[rel]['reference']; group=main[rel]['subset']+'/'+main[rel]['method']
    else:
        refs=list(target.parent.glob('*reference*.wav'));assert len(refs)==1
        ref=refs[0];group='/'.join(Path(rel).parts[1:3])
    f,r,shape,sr,rhash=psd(ref);fy,y,sh2,sr2,yhash=psd(target);assert shape==sh2 and sr==sr2 and np.array_equal(f,fy)
    def band(x,lo,hi):return x[(f>=lo)&(f<hi)].sum()
    def delta(lo,hi):return db(band(y,lo,hi),band(r,lo,hi))
    baseline=delta(12000,15000); tail=delta(17000,20000);profile=[delta(v,v+500) for v in range(14000,20000,500)]
    cross=next((14250+500*i for i in range(len(profile)-2) if max(profile[i:i+3])<=baseline-20),None)
    results.append(dict(group=group,main=rel in main,path=rel,reference=str(ref.relative_to(release)),id=rhash+yhash,channels=shape[1],sample_rate=sr,tail_share=db(band(r,17000,20000),r.sum()),tail=tail,baseline=baseline,low=delta(1000,4000),extra=tail-baseline,tail_like=tail-baseline<=-20,cross=cross,profile=profile))
assert main.keys()<=set(x['path'] for x in results)
def summarise(data):
    t=[x for x in data if x['tail_share']>=-60]
    def q(field,items):
        v=[x[field] for x in items if x[field] is not None]
        return [round(float(a),2) for a in np.percentile(v,[0,50,100])] if v else []
    return dict(n=len(data),tail20=sum(x['tail_like'] for x in data),info60=len(t),tail20_info60=sum(x['tail_like'] for x in t),cross_14500_17500=sum(x['cross'] is not None and 14500<=x['cross']<=17500 for x in t),extra_db_min_med_max=q('extra',data),tail_db_min_med_max=q('tail',data),ref_share_db=q('tail_share',data),cross_centers_info=q('cross',t),low_db_min_med_max=q('low',data),sensitivity={str(s):[sum(x['tail_like'] and x['tail_share']>=s for x in data),sum(x['tail_share']>=s for x in data)] for s in (-70,-50)})
unique=lambda seq:list({x['id']:x for x in seq}.values())
summary={g:summarise([x for x in results if x['group']==g]) for g in sorted(set(x['group'] for x in results))}
for name,seq in [('all',results),('all_unique',unique(results)),('main', [x for x in results if x['main']]),('main_unique',unique([x for x in results if x['main']]))]:summary[name]=summarise(seq)
Path('measurements.json').write_text(json.dumps(results,indent=1));Path('summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary['main']))

