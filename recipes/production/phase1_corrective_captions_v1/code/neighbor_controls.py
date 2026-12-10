"""Positive and negative fixtures for cross-family interchangeability review."""
import json
from captions import K,W,write,job,lines,answers,READ,SIG
from neighbors import QUESTION
FIX=[
("The top end is rolled off and the lower sound still has its body.","The treble is softer overall, while the weight down low is much the same.",True),
("Some of the upper detail is missing but nearby bright sounds remain.","Parts of the high end are thinned, with bright detail still present on either side.",True),
("A layer of grain follows the original sound in level.","There is a noisy overlay that rises and falls with the sound underneath.",True),
("The clip sounds less bright.","The processed sound has lost some brightness.",True),
("The two versions are identical.","Both recordings contain exactly the same sound.",True),
("Some ringing tones lose definition and take on a noise-like texture.","Where there was a distinct pitched sound, there is now a fuzzy, less focused texture.",True),
("The whole top end rolls away, leaving the lower body intact.","There are thin patches among the high details, with other high sounds intact.",False),
("Some clear tones turn fuzzy and lose their pitched edge.","A separate layer of fuzz rides on the original sound.",False),
("The second clip is identical to the reference.","Some parts of the upper detail thin out while nearby parts remain.",False),
("There are thin patches among the higher sounds, alongside other clear bright detail.","A layer of grain rises over the existing sound.",False),
("The upper end gets softer across the board while the lower body remains.","Some of the pitched detail frays into noise in its place.",False),
("Both clips contain the exact same signal.","The second has an extra noisy layer above the reference sound.",False)]
def main():
    js=[];idx=[]
    for t,u,same in FIX:
        t,u=sorted((t,u));j=job('nearest-pair','blind',QUESTION,dict(first=t,second=u),{'result':['distinct','same_or_interchangeable','uncertain']},0)
        js.append(j);idx.append(dict(first=t,second=u,veto_expected=same,rid=j['rid']))
    probes={}
    for x in idx:
        for tag in ('first','second'):
            v=job('read','blind',READ,dict(caption=x[tag]),{'signature':list(SIG.values())+['shared','other'],'style':['natural','technical','broken','unsupported']},0)
            probes[v['rid']]=v;x[tag+'_sig_rid']=v['rid']
    write(K/'control_signatures.jsonl',probes.values())
    write(K/'paircontrols.jsonl',js)
    if (K/'paircontrols.out.jsonl').exists():
        an=answers('paircontrols')
        for x in idx:
            x['decision']=an[x['rid']]['result'];x['passed']=(x['decision']!='distinct')==x['veto_expected']
        if (K/'control_signatures.out.jsonl').exists():
            sig=answers('control_signatures')
            for x in idx:
                f=sig[x['first_sig_rid']]['signature'];s=sig[x['second_sig_rid']]['signature']
                x.update(signatures=[f,s],combined_veto=(x['decision']!='distinct' or f==s or bool({s,f}&{'shared','other'})))
                x['combined_passed']=x['combined_veto']==x['veto_expected']
        (W/'reports/pair_controls.json').write_text(json.dumps(idx,indent=2)+'\n')
        print('Pairwise controls',sum(x['passed'] for x in idx),'/',len(idx))
if __name__=='__main__':main()
