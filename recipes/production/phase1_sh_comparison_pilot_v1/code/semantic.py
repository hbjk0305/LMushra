"""Screen all train/development descriptions against other classes using the parent's offline sentence encoder."""
from common import *
import sys,itertools
from collections import defaultdict
sys.path.insert(0,str(PARENT/'code'))
from publish import matrices
if __name__=='__main__':
    data=[j for stem in ('train.combined','valid') for j in rows(ROOT/'release'/(stem+'.metadata.jsonl'))]
    original={j['description'] for j in rows(PARENT/'release/main.metadata.jsonl')}
    prompts=defaultdict(set);labels={}
    for j in data:
        labels[j['description']]=j['artifact'];prompts[j['artifact']].add(j['description'])
    ts=sorted(labels);idx={s:i for i,s in enumerate(ts)};ms=matrices(ts);out=[];maxima={}
    for a,b in itertools.combinations(CLASSES,2):
        aa=sorted(prompts[a]);bb=sorted(prompts[b])
        assert set(aa).isdisjoint(bb)
        ia=[idx[s] for s in aa];ib=[idx[s] for s in bb];x=ms['sentence'][np.ix_(ia,ib)]
        maxima[a+'/'+b]=float(x.max())
        for i,s in enumerate(aa):
            if s in original:continue
            j=int(np.argmax(x[i,:]));out.append(dict(new=s,artifact=a,other=bb[j],other_artifact=b,cosine=float(x[i,j])))
        for j,t in enumerate(bb):
            if t in original:continue
            i=int(np.argmax(x[:,j]));out.append(dict(new=t,artifact=b,other=aa[i],other_artifact=a,cosine=float(x[i,j])))
        assert all(ms['word'][i,j]<.90 and ms['character'][i,j]<.90 for i in ia for j in ib if ts[i] not in original or ts[j] not in original)
    out.sort(key=lambda j:-j['cosine'])
    write(ROOT/'reports/nearest_new_cross_family.jsonl',out)
    (ROOT/'reports/caption_screen.json').write_text(json.dumps(dict(texts=len(ts),new_unique=len(set(ts)-original),maxima=maxima,nearest_new_max=out[0]['cosine'],new_above_090=sum(r['cosine']>=.90 for r in out),nearest_checks=len(out),method='Offline sentence embeddings plus lexical and directed waveform evidence. Similarity is a review signal.'),indent=2))
    for j in out[:5]:print(j)
