"""Resolve opaque pair/trial keys to ordered waveform arrays for downstream consumers."""
import numpy as np
import soundfile as sf
from shared import W,V1,rows,db,sid
class PairInputs:
    def __init__(self,split):
        if split not in ('train','valid'):raise ValueError(split)
        self.split=split;self.c=db()
        self.virtual={sid('identity-v2',ref):(p,p) for ref,p in self.c.execute('select ref,path from refs where ok and split=?',(split,))}
        self.extra={r['pair_id']:r['audios'] for r in rows(W/'manifests/targeted_audio.jsonl') if r['split']==split}
    def pair(self,i):
        paths=self.virtual.get(i) or self.extra.get(i)
        if paths is None:
            hit=self.c.execute('select t.refpath,t.degpath from p join refs r using(ref) join inputs t using(id) where p.id=? and r.ok and p.split=?',(i,self.split)).fetchone()
            if hit is None:raise KeyError(i)
            paths=[V1/p for p in hit]
        wave=[]
        for path in paths:
            data,rate=sf.read(path,dtype='float32')
            if rate!=44100 or data.shape!=(441000,) or not np.isfinite(data).all():raise ValueError('invalid model waveform')
            wave.append(data)
        return tuple(wave)
    def trial(self,r):return tuple(self.pair(r[role]) for role in ('a','b','x'))
    def close(self):self.c.close()

