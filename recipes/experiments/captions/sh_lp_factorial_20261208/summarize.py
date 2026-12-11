import csv,json
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows=list(csv.DictReader(open('factorial.csv')))
for x in rows:
    for k in x:
        if k not in ('corpus','reference_id'): x[k]=None if x[k]=='' else float(x[k])
refs=json.load(open('references.json'))
assert len(rows)==21*len(refs)==len(set((x['reference_id'],x['start'],x['p'],x['lp']) for x in rows))
assert all(abs(x['db_1000_4000'])<1e-12 for x in rows if not x['lp'] and not x['p'])
cur=json.load(open('curated_waveforms.json'))
assert len(set(j['id'] for j in cur))==len(cur)==960
def med(xs):return float(np.median(xs))
def summarize(r):
    mixes=[x for x in r if x['lp']];pure=[x for x in r if not x['lp']]
    margin=[x['SH_to_LP_db'] for x in mixes]
    return dict(n_mix=len(mixes),n_pure=len(pure),low_db=med([x['db_1000_4000'] for x in pure]),mid_db=med([x['db_4000_14000'] for x in pure]),mix_contrast_db=med([x['selected_db']-x['adjacent_db'] for x in mixes]),margin_db=med(margin),sh_gt3=sum(v>3 for v in margin),within3=sum(abs(v)<=3 for v in margin),lp_gt3=sum(v < -3 for v in margin))
features={str(s):{str(p):summarize([x for x in rows if x['start']==s and x['p']==p]) for p in (.1,.3,.7)} for s in (1000,4000)}
groups={c:dict(n=sum(x['corpus']==c for x in refs),tail_db=med([x['ref_tail_share'] for x in rows if x['corpus']==c and x['start']==0 and x['lp']==0]),p30_low_db=med([x['db_1000_4000'] for x in rows if x['corpus']==c and x['start']==1000 and x['lp']==0 and x['p']==.3])) for c in sorted(set(x['corpus'] for x in refs))}
stats=dict(cells=features,corpora=groups,curated={})
for a in ('SH','LP'):
    t=[x for x in cur if x['a']==a];v=[x for x in t if x['tail_share']>=-60]
    stats['curated'][a]=dict(n=len(t),info60=len(v),tail20=sum(x['tail']-x['base']<=-20 for x in v),median_tail=med([x['tail'] for x in t]),median_base=med([x['base'] for x in t]),median_low=med([x['low'] for x in t]))
Path('signal_summary.json').write_text(json.dumps(stats,indent=2))
plt.rcParams.update({'font.size':10});fig,axes=plt.subplots(1,2,figsize=(9.4,3.85),layout='constrained');colors=['#00776b','#986120'];markers=['o','s']
for i,s in enumerate((1000,4000)):
    sel=features[str(s)]
    axes[0].plot([10,30,70],[sel[str(p)]['low_db'] for p in (.1,.3,.7)],color=colors[i],marker=markers[i],label=f'Holes from {s//1000} kHz')
    vals=[x['SH_to_LP_db'] for x in rows if x['start']==s and x['lp']];axes[1].plot(np.sort(vals),np.arange(1,len(vals)+1)/len(vals)*100,color=colors[i],label=f'{s//1000} kHz start')
axes[0].set(xlabel='Hole probability (%)',ylabel='1–4 kHz energy change (dB)',title='Pure SH on the same 49 references',xticks=[10,30,70]);axes[0].legend(frameon=False)
axes[1].axvspan(-3,3,color='#e1e4e9',alpha=.8);axes[1].axvline(0,color='#555',lw=.7);axes[1].set(xlabel='SH / LP spectral-change ratio (dB)',ylabel='Mixed conditions at or below ratio (%)',title='Which operator changes more of the spectrum?');axes[1].legend(frameon=False)
for ax in axes:ax.grid(axis='y',alpha=.18);ax.spines[['top','right']].set_visible(False)
fig.savefig('training_signal_results.png',dpi=170)
