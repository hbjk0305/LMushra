"""Select source-diverse pairs subject to all-cross-family caption conflict constraints."""
import sys,re,json,itertools,hashlib,unicodedata
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from captions import SIG,rows,answers
from style import req as style_request
from claim_scope import grounded_contrast
from select_pool import W,rank,write,lines,H,D
sys.path.insert(0,str(W/'rubric'))
from prompt import make_label,build_prompt,parse_response
K=W/'work';OUT=W/'release'
TH={'word':.72,'character':.76,'sentence':.78}
def norm(s):return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',s).casefold()))
def matrices(ts):
    import torch
    from transformers import AutoTokenizer,AutoModel
    torch.set_num_threads(4)
    path=K/'encoder';tok=AutoTokenizer.from_pretrained(path,local_files_only=True);model=AutoModel.from_pretrained(path,local_files_only=True).eval()
    enc=[]
    with torch.inference_mode():
        for k in range(0,len(ts),96):
            batch=tok(ts[k:k+96],padding=True,truncation=True,return_tensors='pt')
            att=batch['attention_mask'].unsqueeze(-1)
            z=(model(**batch).last_hidden_state*att).sum(1)/att.sum(1)
            enc.append(torch.nn.functional.normalize(z).numpy())
    emb=np.vstack(enc)
    def lex(analyzer,ns):
        x=TfidfVectorizer(analyzer=analyzer,ngram_range=ns,sublinear_tf=True,dtype=np.float32).fit_transform([norm(t) for t in ts])
        return (x@x.T).toarray()
    return dict(sentence=emb@emb.T,word=lex('word',(1,2)),character=lex('char_wb',(3,5)))
def main():
    rr={r['pair_id']:r for r in rows()};ans=answers('reviews');style_verdicts=answers('styles')
    cc=list(lines(K/'candidates.jsonl'));good=[]
    if (K/'editcheck.out.jsonl').exists():
        extra_answers=answers('editcheck');ans.update(extra_answers);style_verdicts.update(extra_answers);cc+=list(lines(K/'qualifier_edits.jsonl'))
    for c in cc:
        r=rr[c['pair_id']];rd=ans.get(c['read'],{});jd=ans.get(c['judge'],{})
        c['style_v2']=style_request(c['text'])['rid']
        if grounded_contrast(r['artifact'],c['text']) and style_verdicts.get(c['style_v2'],{}).get('result')=='pass' and rd.get('signature')==SIG[r['artifact']] and jd.get('result')=='pass':good.append(c)
    print('eligible options by class',Counter(rr[c['pair_id']]['artifact'] for c in good),flush=True)
    ts=sorted({c['text'] for c in good});ti={t:i for i,t in enumerate(ts)};mat=matrices(ts)
    clash=np.zeros((len(ts),len(ts)),dtype=bool)
    for name,x in mat.items():clash|=x>=TH[name]
    vp=K/'pair_veto.json'
    if vp.exists():
        for t,u in json.loads(vp.read_text()):
            if t in ti and u in ti:clash[ti[t],ti[u]]=clash[ti[u],ti[t]]=True
    normalized=[norm(t) for t in ts]
    bucket=defaultdict(list)
    for i,t in enumerate(normalized):bucket[t].append(i)
    for v in bucket.values():clash[np.ix_(v,v)]=True
    opts=defaultdict(list)
    for c in good:opts[c['pair_id']].append(c)
    claimed={};chosen={};usage=Counter();byclass=defaultdict(list);refcount=Counter();grcount=Counter();freq=Counter()
    def admissible(pid,c):
        r=rr[pid];a=r['artifact'];i=ti[c['text']]
        if usage[i]>=12 and a!='none':return False
        return not any(clash[i,other].any() for b,other in byclass.items() if a!=b and other)
    def order(pid):
        return sorted(opts[pid],key=lambda c:(c['origin']=='authored_grounded_reserve',usage[ti[c['text']]],c['origin']!='retained_V2',rank(str(c))))
    def add(pid,c):
        r=rr[pid];a=r['artifact'];i=ti[c['text']];chosen[pid]=c
        if usage[i]==0:byclass[a].append(i)
        usage[i]+=1
        if 'extrapolation' not in r:
            freq[a]+=1;refcount[a,r['reference_id']]+=1;grcount[a,r['source_group']]+=1
    # The 100 rendered cases are a fixed coverage matrix. Process the most constrained first.
    extra=[i for i,r in rr.items() if 'extrapolation' in r]
    for pid in sorted(extra,key=lambda i:(len(opts[i]),rank(i))):
        for c in order(pid):
            if admissible(pid,c):add(pid,c);break
        else:raise RuntimeError('No appropriate supplement caption: '+pid)
    mainrows=[r for r in rr.values() if 'extrapolation' not in r and opts[r['pair_id']]]
    caps={**dict.fromkeys(('LP','SH','UN','QN'),450),'none':200}
    refs=defaultdict(dict)
    for r in mainrows:refs[r['reference_id']][r['artifact']]=r
    # Reference ordering interleaves corpora and recording groups, especially for LP/SH.
    from select_pool import balanced_refs
    info={r['reference_id']:(r['corpus'],r['source_group']) for r in mainrows}
    ordered=balanced_refs(refs,info)
    for ref in ordered:
        v=refs[ref]
        if not ('LP' in v and 'SH' in v and freq['LP']<450 and freq['SH']<450):continue
        p=v['LP']['pair_id'];s=v['SH']['pair_id'];pair=None
        for a in order(p):
            if not admissible(p,a):continue
            for b in order(s):
                if admissible(s,b) and not clash[ti[a['text']],ti[b['text']]]:pair=(a,b);break
            if pair:break
        if pair:add(p,pair[0]);add(s,pair[1])
    for ref in ordered:
        for a,r in refs[ref].items():
            pid=r['pair_id']
            if freq[a]>=caps[a] or pid in chosen:continue
            for c in order(pid):
                if admissible(pid,c):add(pid,c);break
    print('accepted main counts',dict(freq),flush=True)
    if dict(freq)!=caps:raise RuntimeError('Insufficient passing candidates; do not relax screens')
    reports={};cross=0
    for a,b in itertools.combinations(sorted(caps),2):
        a_ids=[ti[c['text']] for i,c in chosen.items() if rr[i]['artifact']==a]
        b_ids=[ti[c['text']] for i,c in chosen.items() if rr[i]['artifact']==b]
        sel=np.ix_(a_ids,b_ids);n=len(a_ids)*len(b_ids);cross+=n
        assert not clash[sel].any()
        reports[a+'/'+b]=dict(n=n,flagged=0,maximum={k:float(z[sel].max()) for k,z in mat.items()})
    with (D/'train.metadata.jsonl').open('rb') as parent:
        for name,cond in [('main',False),('supplement',True)]:
            out=[];meta=[]
            for pid in sorted(chosen,key=rank):
                c=chosen[pid];r=rr[pid]
                if ('extrapolation' in r)!=cond:continue
                a=r['artifact'];q=r['estimated_quality_mean'];t=c['text'];label=make_label(a,t,q)
                exp=parse_response(label);assert exp and exp['degradation_type']==a
                out.append(dict(messages=[dict(role='user',content=build_prompt()),dict(role='assistant',content=label)],audios=r['paths']))
                parent.seek(r['parent_source_offset' if cond else 'parent_offset']);old=json.loads(parent.readline())
                assert old['pair_id']==r.get('parent_reference_pair_id',pid) and old['reference_id']==r['reference_id']
                side=dict(r);side.pop('description',None)
                side.update(description=t,caption_action=c['origin'],prior_caption=r['description'],caption_review_ids={'blind':c['read'],'facts':c['judge'],'style_v2':c['style_v2']},human_mushra_score=None,perceived_severity=None,split='train',rubric_integer=exp['mushra_score'],rubric_quality_category=('Bad','Poor','Fair','Good','Excellent')[min(exp['mushra_score']//20,4)],quality_target_source='experimental_extrapolation' if cond else old['quality_target_source'])
                if cond:side['reference_provenance']=old['source_eligibility']
                else:side['parent_metadata']=old
                if 'pre_edit_text' in c:side.update(pre_edit_text=c['pre_edit_text'],edit_reason=c['edit_reason'])
                meta.append(side)
            write(OUT/(name+'.rubric.jsonl'),out);write(OUT/(name+'.metadata.jsonl'),meta)
    cnt=lambda pairs:dict(Counter(pairs))
    main=[rr[i] for i in chosen if 'extrapolation' not in rr[i]]
    result=dict(main=caps,supplement=cnt(rr[i]['artifact']+'_'+rr[i]['estimated_quality_category'] for i in extra),source_groups=len({r['source_group'] for r in main}),references=len({r['reference_id'] for r in main}),corpora=cnt(r['corpus'] for r in main),same_reference_LP_SH=len({r['reference_id'] for r in main if r['artifact']=='SH'}&{r['reference_id'] for r in main if r['artifact']=='LP'}),unique_texts_by_family={k:len(v) for k,v in byclass.items()},caption_origin=cnt(c['origin'].split('_')[0] for c in chosen.values()),qualified_options=len(good),reviewed_options=len(cc),combined_cross_pairs=cross,thresholds=TH,family_comparisons=reports,encoder='sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41')
    (W/'reports/selection.json').write_text(json.dumps(result,indent=2)+'\n')
    print('all cross-family flags zero;',cross,'comparisons',flush=True)
if __name__=='__main__':main()
