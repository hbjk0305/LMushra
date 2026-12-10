"""Remove an unsupported strength adjective, then submit the exact new wording to all three readers."""
import re
from captions import *
from claim_scope import grounded_contrast
from style import req as style_job
def main():
    rs={r['pair_id']:r for r in rows()}; done={**answers('reviews'),**answers('styles')};jobs={};edits=[]
    for c in lines(K/'candidates.jsonl'):
        a=rs[c['pair_id']]['artifact']
        if a not in ('QN','LP','SH','UN') or grounded_contrast(a,c['text']):continue
        # Only edit an explicit degree adjective/adverb; keep all remaining words and the proposition.
        t=re.sub(r'\b(?:(?:very|quite|relatively)\s+)?(?:subtle|slight|faint)(?:ly)?\s+', '',c['text'],flags=re.I)
        t=re.sub(r'\b([Aa]) ([aeiouAEIOU])',lambda z:z[1]+'n '+z[2],t)
        if not t or t==c['text']:continue
        t=t[0].upper()+t[1:]
        if not clean(t) or not grounded_contrast(a,t):continue
        rd=job('read','blind',READ,dict(caption=t),{'signature':list(SIG.values())+['shared','other'],'style':['natural','technical','broken','unsupported']},0)
        jd=job('fact','review',JUDGE,dict(caption=t,verified_facts=FACT[a]),{'result':['pass','reject']},0);st=style_job(t)
        for j in [rd,jd,st]:
            if j['rid'] not in done:jobs[j['rid']]=j
        edits.append(dict(pair_id=c['pair_id'],text=t,origin='edited_'+c['origin'],read=rd['rid'],judge=jd['rid'],pre_edit_text=c['text'],edit_reason='unsupported_degree_word'))
    write(K/'qualifier_edits.jsonl',edits);write(K/'editcheck.jsonl',jobs.values());print('edited options',len(edits),'new review requests',len(jobs))
if __name__=='__main__':main()
