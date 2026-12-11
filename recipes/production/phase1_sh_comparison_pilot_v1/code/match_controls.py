"""Pair LP controls with positive SH on the same original excerpt; stratify on measured magnitude distance."""
from common import *
from functools import lru_cache
import soundfile as sf,sys
from scipy.optimize import linear_sum_assignment
sys.path.insert(0,str(PROJECT/'LMushra/src'))
from deepmushra_data.stft import analyze,STFTConfig
@lru_cache(maxsize=4)
def spectrum(path):
    x,sr=sf.read(path,always_2d=True);return abs(analyze(x,sr,STFTConfig())[2][...,0])
def distance(paths):
    r,y=map(spectrum,paths);return db(np.sum((y-r)**2),np.sum(r**2))
if __name__=='__main__':
    data=[j for j in rows(ROOT/'release/valid.metadata.jsonl') if j['artifact'] in ('SH','LP')]
    sizes={j['pair_id']:distance(j['paths']) for j in sorted(data,key=lambda j:(j['paths'][0],j['pair_id']))}
    used=set();out=[]
    for lp in (m for m in data if m['condition']=='lp_only'):
        options=[s for s in data if s['reference_id']==lp['reference_id'] and s['artifact']=='SH' and s['pair_id'] not in used]
        if not options: continue
        best=min(options,key=lambda s:abs(sizes[s['pair_id']]-sizes[lp['pair_id']]))
        used.add(best['pair_id']);d=sizes[best['pair_id']]-sizes[lp['pair_id']]
        out.append(dict(reference_id=lp['reference_id'],source_group=lp['source_group'],corpus=lp['corpus'],sh_pair_id=best['pair_id'],lp_pair_id=lp['pair_id'],sh_distance_db=sizes[best['pair_id']],lp_distance_db=sizes[lp['pair_id']],difference_db=d,within_3db=abs(d)<=3))
    write(ROOT/'release/valid.lp_sh_controls.jsonl',out)
    print('same-source comparisons',len(out),'within 3 dB',sum(x['within_3db'] for x in out))

    # Match additional controls within each corpus across distinct clips.
    # Optimize cardinality first, then distance, with no reused pair in this panel.
    cross=[]
    for corpus in sorted({j['corpus'] for j in data}):
        lp=[j for j in data if j['corpus']==corpus and j['artifact']=='LP']
        sh=[j for j in data if j['corpus']==corpus and j['artifact']=='SH']
        cost=np.full((len(lp),len(sh)+len(lp)),10000.0)
        for i,a in enumerate(lp):
            for k,b in enumerate(sh):
                dist=abs(sizes[a['pair_id']]-sizes[b['pair_id']])
                cost[i,k]=dist if a['reference_id']!=b['reference_id'] and dist<=1 else 20000
        ii,kk=linear_sum_assignment(cost)
        for i,k in zip(ii,kk):
            if k>=len(sh) or cost[i,k]>1:continue
            a=lp[i];b=sh[k];cross.append(dict(corpus=corpus,sh_pair_id=b['pair_id'],lp_pair_id=a['pair_id'],sh_reference=b['reference_id'],lp_reference=a['reference_id'],sh_source_group=b['source_group'],lp_source_group=a['source_group'],sh_distance_db=sizes[b['pair_id']],lp_distance_db=sizes[a['pair_id']],absolute_difference_db=cost[i,k]))
    write(ROOT/'release/valid.lp_sh_energy_controls.jsonl',cross)
    print('within-corpus different-clip controls within 1 dB',len(cross))
