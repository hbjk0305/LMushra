import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
rows=[r for r in json.load(open('measurements.json')) if r['group']=='2024-icassp/SH']
fig,axes=plt.subplots(1,4,figsize=(12,3),sharex=True,sharey=True,layout='constrained')
for ax,item,title in zip(axes,sorted(set(r['path'].split('/')[-2] for r in rows)),['Choral','Glockenspiel','Amateur on Purpose','Creature from the Blackjack Table']):
    for r in rows:
        if r['path'].split('/')[-2]!=item:continue
        n=int(Path(r['path']).name.split('_')[0][2:]);ax.plot(np.arange(14.25,20,.5),r['profile'],c=plt.cm.viridis(n/85),label=str(n)+'%',lw=1.4)
    ax.axvline(16,c='#777',lw=.8,ls='--');ax.set_title(title,fontsize=10);ax.set_xlabel('Frequency (kHz)');ax.grid(axis='y',alpha=.2)
axes[0].set_ylabel('Processed / reference power (dB)');axes[-1].legend(fontsize=7,frameon=False,title='Probability',title_fontsize=7)
fig.savefig('original_sh_profiles.png',dpi=170)
