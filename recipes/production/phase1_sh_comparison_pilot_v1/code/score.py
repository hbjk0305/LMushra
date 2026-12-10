"""Compare independently produced inference records to pilot truth using verified IDs or both audio paths."""
from common import *
from collections import defaultdict,Counter
import argparse
GOLD=list(rows(ROOT/'release/valid.metadata.jsonl'))
BY_ID={m['pair_id']:m for m in GOLD};BY_AUDIO={tuple(m['paths']):m['pair_id'] for m in GOLD}
def read_predictions(path):
    results={}
    for p in rows(path):
        key=p.get('pair_id');paths=p.get('audios')
        if paths is not None:
            mapped=BY_AUDIO[tuple(paths)];assert key in (None,mapped),'ID/audio mismatch';key=mapped
        assert key in BY_ID and key not in results,'Unknown or duplicate pair'
        value=p.get('response',p.get('prediction'))
        if isinstance(value,str):
            try:value=json.loads(value)
            except ValueError:value=None
        ok=isinstance(value,dict) and set(value)=={'description','degradation_type'} and isinstance(value.get('description'),str) and bool(value['description'].strip()) and isinstance(value.get('degradation_type'),str) and value['degradation_type'] in CLASSES
        results[key]=value['degradation_type'] if ok else 'invalid'
    assert results.keys()==BY_ID.keys(),'Incomplete predictions: every validation row is required'
    return results
def metric(ms,p):
    c=Counter((m['artifact'],p[m['pair_id']]) for m in ms)
    def rate(a,b):
        n=sum(v for (t,_),v in c.items() if t==a);return c[a,b]/n if n else None
    return dict(n=len(ms),invalid=sum(v for (_,o),v in c.items() if o=='invalid'),accuracy=sum(v for (a,b),v in c.items() if a==b)/len(ms),sh_recall=rate('SH','SH'),sh_as_lp=rate('SH','LP'),lp_as_sh=rate('LP','SH'),identity_as_sh=rate('none','SH'),confusion={a:{b:c[a,b] for b in (*CLASSES,'invalid')} for a in CLASSES})
def strata(ms,p):
    out={}
    for key in ('condition','corpus','start_hz','background_hz','hole_probability'):
        buckets=defaultdict(list)
        for m in ms:
            value=m.get(key,m['parameters'].get(key));buckets[str(value)].append(m)
        out[key]={s:metric(values,p) for s,values in buckets.items()}
    return out
def differences(base,trial):
    gs=sorted({m['source_group'] for m in GOLD});idx={g:i for i,g in enumerate(gs)};rng=np.random.default_rng(44100)
    # Cluster multisets sampled with replacement.
    W=np.array([np.bincount(rng.integers(0,len(gs),len(gs)),minlength=len(gs)) for _ in range(2000)])
    report={}
    for a,b,key in [('SH','SH','sh_recall'),('SH','LP','sh_as_lp'),('LP','SH','lp_as_sh'),('none','SH','identity_as_sh')]:
        den=np.zeros(len(gs));diff=den.copy()
        for m in GOLD:
            if m['artifact']!=a:continue
            i=idx[m['source_group']];k=m['pair_id'];den[i]+=1;diff[i]+=int(trial[k]==b)-int(base[k]==b)
        n=W@den;boot=(W@diff)[n>0]/n[n>0]
        report[key]=dict(candidate_minus_baseline=float(diff.sum()/den.sum()),paired_group_bootstrap_95=np.percentile(boot,[2.5,97.5]).tolist(),clusters=int((den>0).sum()))
    return report
if __name__=='__main__':
    pa=argparse.ArgumentParser();pa.add_argument('predictions',type=Path);pa.add_argument('--baseline',type=Path);pa.add_argument('--caption-reads',type=Path,help='Optional independent caption-only review with pair_id and signature.');args=pa.parse_args()
    trial=read_predictions(args.predictions)
    report=dict(overall=metric(GOLD,trial),by=strata(GOLD,trial))
    if args.baseline:report['paired_deltas']=differences(read_predictions(args.baseline),trial)
    pairs=list(rows(ROOT/'release/valid.lp_sh_controls.jsonl'))
    report['matched_lp_sh']={str(t):{'n':len(p),'both_correct':sum(trial[m['lp_pair_id']]=='LP' and trial[m['sh_pair_id']]=='SH' for m in p)} for t,p in [('all',pairs),('within_3dB',[m for m in pairs if m['within_3db']])]}
    energy=list(rows(ROOT/'release/valid.lp_sh_energy_controls.jsonl'))
    report['within_corpus_energy_matched']={'n':len(energy),'both_correct':sum(trial[m['lp_pair_id']]=='LP' and trial[m['sh_pair_id']]=='SH' for m in energy)}
    if args.caption_reads:
        forms={'selective_loss','broad_rolloff','replacement','added_noise','identity','unclear'}
        signatures={}
        for j in rows(args.caption_reads):
            k=j['pair_id'];assert k in BY_ID and k not in signatures and j['signature'] in forms
            signatures[k]=j['signature']
        assert signatures.keys()==BY_ID.keys()
        for a in ('LP','SH'):
            ms=[m for m in GOLD if m['artifact']==a]
            report.setdefault('blind_caption_signatures',{})[a]=dict(Counter(signatures[m['pair_id']] for m in ms))
    print(json.dumps(report,indent=2))
