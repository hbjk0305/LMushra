"""Grounded caption writing, blind signature reading, separate evidence review; replay receipts are stored."""
import json,sys,hashlib,re
from pathlib import Path
from collections import Counter
from select_pool import W,rank,write,lines
from reserve import RESERVE
K=W/'work'
WRITE="""Write a natural short listening comparison for one pair of audio clips, as for a listener comparing two versions. Use only the supplied differences. Convey the acoustic pattern and, where warranted, what still comes through. Ordinary varied English, one or two sentences, roughly 8 to 35 words. No preamble or first-person listening claim. Do not name the effect, guess instruments or words, estimate hearing, quality or annoyance, quantify the change, or report the filter, mask, signal processing, power, bins, cells or reconstruction. Do not invent timing from a spectral measurement. Do not explain the training task. The supplied measurements ground the prose; keep numbers out of it. Be specific enough that generic darkening cannot substitute for selective thinning, and added texture cannot substitute for the loss of a pitched component. For note-like components describe their tonal quality without guessing actual notes or instruments. Return the description in result."""
READ="""You see ONLY a proposed description, never its label or measurements. Classify the literal comparative acoustic claim and its scope. broad_rolloff = treble broadly loses its bright edge with lower sound retained or an overall narrowing at the upper end. selective_loss = some spectral detail is thinner or absent among other upper detail that carries through. replacement = a pitched or ringing component loses its definition and acquires a noise-like or diffuse quality in its place. addition = a separate rough/noisy layer on top of existing sound. identity = the two signals match. shared = generic brightness loss, generic noise, ambiguous between signatures, or no distinguishing comparison. other = contradictions or another effect. A named effect, technical keyword or the mere word 'gap' never suffices. Handle negation literally. Flag if it reads like a technical report, malformed English, or asserts an unsupported event, severity, timing or audibility. Return signature and style."""
JUDGE="""Check one proposed listening-style caption against the verified acoustic facts for its pair. Require its primary distinguishing claim to be grounded. Reject claims about identifiable sources, hearing, quality, clipping, events or timing not actually established. Noise that tracks level is supported only if the facts state that. Selective variation across frequencies at a given time does not establish dropouts across time. A preserved lower range means similar energy/weight, not a bit-identical waveform or preserved pitch of everything. Reduced contrast of selected tonal peaks does not imply a changed musical pitch. The differences may be subtle; there is no listening ground truth about strength. Exact identity permits an unqualified equivalence statement. Allow natural tentative comparisons and ordinary descriptions such as bright or grainy when they express the supplied change. Reject lab reports and generic lines that would also describe another different mechanism. Return pass or reject."""
FACT={'LP':'Loss extends broadly across the upper end. Lower sound keeps much the same weight. Describe the overall roll-off in brightness against that preserved lower range.',
'SH':'Some parts of the upper sound are thinned or missing while other detail in that same upper range still comes through. This is selective across nearby frequencies. No timing observations are provided.',
'UN':'Selected pitched components lose definition; their sharply focused ringing quality gives way to a more diffuse, noise-like texture in those parts. This replaces existing tonal detail.',
'QN':'The existing sound remains underneath a separate layer of grain/noise. The strength of this extra layer tends to rise and fall with the underlying sound.',
'none':'These are the same samples in both positions. All sounds and their timing match exactly.'}
SIG={'LP':'broad_rolloff','SH':'selective_loss','UN':'replacement','QN':'addition','none':'identity'}
OPT=['Start with what changes.','Use a direct comparison.','Where grounded, start with what carries through.','Use plain words someone might say in conversation.','Try a compact single sentence.','Two short clauses are enough.','Describe the texture or balance first.','Focus on the difference a reader could compare.']
def rows():return [r for file in ('evidence','extra') for r in lines(K/(file+'.jsonl')) if r['eligible_evidence']]
def schema(fields):
    return dict(type='object',properties={k:dict(type='string',**({'enum':v} if v else {})) for k,v in fields.items()},required=list(fields),additionalProperties=False)
def pack(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'))
def job(tag,pid,system,body,fields,temp):
    rid=hashlib.sha256(pack([tag,pid,system,body,fields]).encode()).hexdigest()
    return dict(rid=rid,pair_id=pid,messages=[dict(role='system',content=system),dict(role='user',content=pack(body))],temperature=temp,seed=int(rid[:8],16)%2147483647,schema=schema(fields))
def card(r):return {'verified_difference':FACT[r['artifact']],'signal_evidence':{k:round(v,4) if isinstance(v,float) else v for k,v in r['evidence'].items() if k!='operator'}}
def writejobs():
    jobs=[]
    for r in rows():
        if r['artifact']=='none':continue
        pid=r['pair_id']
        for i in range(3 if 'extrapolation' in r else 1):
            j=job('writing-'+str(i),pid,WRITE,dict(card(r),style=OPT[(int(rank(pid).hex()[:5],16)+i)%len(OPT)]),{'result':None},.9)
            jobs.append(j)
    write(K/'writing.jsonl',jobs)
def answers(name):
    return {x['rid']:json.loads(x['raw']) for x in lines(K/(name+'.out.jsonl')) if x['finish']=='stop'}
def clean(t):
    return (isinstance(t,str) and 5<=len(t.split())<=48 and not re.search(r'\d|\b(?:bandwidth limitation|low[- ]pass|spectral holes|unmasked noise|quantization|cells?|signal processing|aggregate|reconstruction|time.frequency|mushra|perceptibly|inaudible|obviously|audibly|audible|clipping|singer|piano|guitar|cymbal|drums?|speech|underwater|stft)\b',t,re.I) and not re.search(r'\ba (but|and|[aeiou]\w+)\b',t,re.I))
IDENT=['The two versions match exactly.','The processed clip sounds exactly the same as the reference.','Everything in the reference is unchanged in the second clip.','Both clips contain the very same sound.','There is no change between the two versions.','The second version matches the reference from start to finish.','The sound is identical in both clips.','The two recordings match throughout.']
def reviewjobs():
    rr={r['pair_id']:r for r in rows()};choices={i:[] for i in rr}
    for pid,r in rr.items():
        original=r['description']
        if r['artifact']=='none':
            choices[pid].append((IDENT[int(rank(pid).hex()[:7],16)%len(IDENT)],'identity_copy_convention'))
        elif original and clean(original):choices[pid].append((original,'retained_V2'))
    for pid,r in rr.items():
        if 'extrapolation' in r:
            for t in RESERVE[r['artifact']]:choices[pid].append((t,'authored_grounded_reserve'))
    ans=answers('writing')
    for j in lines(K/'writing.jsonl'):
        if j['rid'] in ans:
            s=ans[j['rid']].get('result','').strip()
            if clean(s):choices[j['pair_id']].append((s,'teacher_'+j['rid']))
    reader={};judge={};candidates=[]
    for i,cs in choices.items():
        r=rr[i]
        for text,provenance in cs:
            # Reader receives only the text. Evidence review shares a request only for matching text and fact statement.
            j=job('read','blind',READ,dict(caption=text),{'signature':list(SIG.values())+['shared','other'],'style':['natural','technical','broken','unsupported']},0)
            reader[j['rid']]=j
            v=job('fact','review',JUDGE,dict(caption=text,verified_facts=FACT[r['artifact']]),{'result':['pass','reject']},0);judge[v['rid']]=v
            candidates.append(dict(pair_id=i,text=text,origin=provenance,read=j['rid'],judge=v['rid']))
    write(K/'candidates.jsonl',candidates);write(K/'reviews.jsonl',list(reader.values())+list(judge.values()))
    print('QA requests',len(reader),len(judge),'candidates',len(candidates))
if __name__=='__main__': {'write':writejobs,'review':reviewjobs}[sys.argv[1]]()
