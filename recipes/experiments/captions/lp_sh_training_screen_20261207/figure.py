"""Paired attenuation maps from frozen training waveforms; no residual or evaluation inputs."""
import json, sys
from pathlib import Path
from hashlib import sha256
import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

here=Path(__file__).resolve().parent
root=here.parents[2]
sys.path.insert(0,str(root/'LMushra/src'))
from deepmushra_data.stft import analyze,STFTConfig
import sqlite3
h=root/'production/phase1_real_speech_music_v2_curated_half_v1'
demo=json.loads((here/'same_reference_evidence.json').read_text())
db=sqlite3.connect((h/'work/build.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
fig,axes=plt.subplots(2,1,sharex=True,sharey=True,figsize=(10,5.6),layout='constrained')
cmap=plt.get_cmap('magma').copy()
cmap.set_bad('#bfc3c9')
with (root/'production/phase1_real_speech_music_v2/manifests/base_audio_index.jsonl').open('rb') as f:
    for ax,a,title in zip(axes,['LP','SH'],['LP · fixed low-pass cutoff','SH · selected upper bands change over time']):
        pid=demo[a]['id'];off,=db.execute('select off from candidates where id=?',(pid,)).fetchone()
        f.seek(off); b=json.loads(f.readline()); assert b['pair_id']==pid
        powers=[]
        for role in ['reference','degraded']:
            file=Path(b['audio_paths'][role]);assert sha256(file.read_bytes()).hexdigest()==b['sha256'][role]
            y,sr=sf.read(file,always_2d=True); freq,t,z=analyze(y,sr,STFTConfig());powers.append(abs(z[:,:,0])**2)
        x,y=powers
        active=x>=(x.max()*1e-8)
        change=10*np.log10(np.maximum(x,1e-30)/np.maximum(y,1e-30))
        data=np.ma.array(change,mask=~active)
        xt=np.r_[t-(t[1]-t[0])/2,t[-1]+(t[1]-t[0])/2]
        yf=np.r_[freq-(freq[1]-freq[0])/2,freq[-1]+(freq[1]-freq[0])/2]/1000
        im=ax.pcolormesh(xt,yf,data.T,cmap=cmap,norm=Normalize(0,30,clip=True),rasterized=True)
        ax.set(title=title,ylabel='Frequency (kHz)',ylim=(0,22.05),xlim=(0,10))
        ax.set_title(title,loc='left',size=11,fontweight='bold')
axes[-1].set_xlabel('Time (s)')
cb=fig.colorbar(im,ax=axes,shrink=.9);cb.set_label('Attenuation relative to reference (dB)')
fig.suptitle('One EARS clip, two degradations, one identical training caption',fontsize=15,fontweight='bold')
fig.supxlabel('Gray: reference magnitude below −80 dB relative to its peak. Scale clipped to 0–30 dB.',fontsize=9)
fig.savefig(here/'same_reference_attenuation.png',dpi=140)
