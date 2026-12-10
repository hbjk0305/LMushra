"""Fresh label-blind comparison of close cross-class descriptions, including supplement rows."""
from itertools import combinations
from collections import defaultdict
import sys, json
import numpy as np
from captions import W, K, lines, write, job, answers
from publish import matrices
QUESTION="""Compare only the main acoustic claim of the two listening descriptions. Decide same_or_interchangeable if they are paraphrases, express only a shared generic change, or could be swapped between examples without losing an identifiable acoustic distinction. Decide distinct when they express positively different patterns, e.g. broad reduction versus selective thinning among remaining detail, or added noise versus an existing tonal component becoming noise-like. Do not require the words hole or gap. An exact identity statement conflicts with a positive change statement even if they share vocabulary. If inconclusive, choose uncertain. Consider scope, direction, negation and what is preserved. Return result only."""
def main(tag):
    rr=[r for fn in ('main','supplement') for r in lines(W/'release'/(fn+'.metadata.jsonl'))]
    ts=sorted({r['description'] for r in rr});lookup={s:i for i,s in enumerate(ts)}
    by=defaultdict(set)
    for r in rr:by[r['artifact']].add(lookup[r['description']])
    mat=matrices(ts)['sentence']
    old={}
    for p in sorted(K.glob('neighbors*.out.jsonl')):
        old.update({r['rid']:json.loads(r['raw'])['result'] for r in lines(p) if r['finish']=='stop'})
    pending={};selected=[];fail=[]
    for a,b in combinations(sorted(by),2):
        ax,ay=sorted(by[a]),sorted(by[b]);sub=mat[np.ix_(ax,ay)].ravel()
        # Top 24 text pairs per class contrast and all additional pairs at >=0.70 sentence cosine.
        order=np.argsort(-sub,kind='stable')
        for j,pos in enumerate(order):
            if j>=24 and sub[pos]<.70:break
            li,ri=divmod(int(pos),len(ay));t,u=sorted((ts[ax[li]],ts[ay[ri]]))
            req=job('nearest-pair','blind',QUESTION,dict(first=t,second=u),{'result':['distinct','same_or_interchangeable','uncertain']},0)
            rid=req['rid'];out=old.get(rid);selected.append(dict(families=[a,b],first=t,second=u,cosine=float(sub[pos]),rid=rid,decision=out))
            if out is None:pending[rid]=req
            elif out!='distinct':fail.append([t,u])
    write(K/(tag+'.jsonl'),pending.values());write(W/'reports'/(tag+'.jsonl'),selected)
    p=K/'pair_veto.json';prior=json.loads(p.read_text()) if p.exists() else []
    p.write_text(json.dumps(sorted({tuple(x) for x in prior+fail}),ensure_ascii=False,indent=1))
    print('reviewed-candidate shortlist',len(selected),'new requests',len(pending),'non-distinct',len(fail),'cumulative vetos',len(json.loads(p.read_text())))
if __name__=='__main__':main(sys.argv[1])
