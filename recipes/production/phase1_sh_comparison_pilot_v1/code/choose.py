from common import *
from collections import defaultdict,Counter
import soundfile as sf
from scipy.signal import welch
def extract(split):
    if split=='train':
        src=rows(PARENT/'release/main.metadata.jsonl')
    else:src=rows(MIX/'valid.metadata.jsonl')
    pool={}
    for j in src:
        r=j['reference_id']
        if r in pool:continue
        if split=='train':
            path=j['paths'][0];parent=j['parent_sha256'];assert j['split']=='train'
        else:
            assert j['caption_split']=='valid'
            path=j['curated_sidecar']['audios'][0];parent=j['source_eligibility']['parent_sha256']
        assert Path(path).stem==r
        pool[r]=dict(reference_id=r,source_group=j['source_group'],source_path=path,parent_sha256=parent,corpus=j['corpus'],domain=j['domain'],split=split)
    return pool
def select(split,n):
    pool=extract(split);ret=[]
    for corpus in sorted({j['corpus'] for j in pool.values()}):
        cand=sorted([j for j in pool.values() if j['corpus']==corpus],key=lambda j:digest(j['reference_id']))
        for j in cand:
            x,sr=sf.read(j['source_path'],dtype='float32');assert sr==44100 and x.shape==(441000,)
            f,p=welch(x,fs=sr,nperseg=2048,detrend=False)
            j['tail_share_db']=db(p[(f>=17000)&(f<20000)].sum(),p.sum())
            j['upper_share_db']=db(p[(f>=4000)&(f<14000)].sum(),p.sum())
        used=Counter()
        for i in range(n):
            # Alternate high-tail and broader coverage. Avoid silent upper bands for SH.
            eligible=[j for j in cand if j['upper_share_db']>-47 and (i%3==2 or j['tail_share_db']>-48)]
            if not eligible:eligible=[j for j in cand if j['upper_share_db']>-47] or cand
            j=min(eligible,key=lambda r:(used[r['source_group']],digest(r['reference_id'])))
            cand.remove(j);used[j['source_group']]+=1;ret.append(j)
    return ret
if __name__=='__main__':
    v=select('valid',3);t=select('train',6)
    for k in ('reference_id','parent_sha256','source_group'):assert not {j[k] for j in t}&{j[k] for j in v}
    assert len(t)==42 and len(v)==21
    write(ROOT/'work/references.jsonl',t+v)
