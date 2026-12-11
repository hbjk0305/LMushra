from common import *
from language import *
from collections import Counter,defaultdict
import sys
sys.path.insert(0,str(PARENT/'code'))
from evidence import evidence,read
REL=ROOT/'release'
def caption(r):
    a=r['artifact'];split=r['split']
    banks={'train':{'LP':LP_TRAIN,'SH':SH_TRAIN,'none':ID_TRAIN},'valid':{'LP':LP_DEV,'SH':SH_DEV,'none':ID_DEV}}
    bank=banks[split][a]
    key=(a,r['reference_id'],r['slot']) if a=='SH' else r['pair_id']
    return bank[int(digest(key)[:12],16)%len(bank)]
def annotated(r):
    m=dict(r);m['description']=caption(r);m['caption_provenance']='evidence_gated_authored_v1'
    m['differential_operators']=[] if r['artifact']=='none' else [r['artifact']]
    m['reference_operators']=['LP'] if r['background_hz'] else []
    m['processed_operators']=m['reference_operators']+m['differential_operators']
    m['residual_policy']='virtual: decoded processed minus decoded reference'
    return m
def old(m):
    keep=('pair_id','artifact','reference_id','source_group','parent_sha256','corpus','domain','paths','estimated_quality_mean','quality_target_source','human_mushra_score','perceived_severity','parameters','description','evidence','split')
    return dict({k:m.get(k) for k in keep},condition='curated_main_replay',background_hz=0,source_path=m['paths'][0],caption_provenance=m['caption_action'],canonical_metadata=str(PARENT/'release/main.metadata.jsonl'),reference_operators=[],processed_operators=[] if m['artifact']=='none' else [m['artifact']],differential_operators=[] if m['artifact']=='none' else [m['artifact']])
def dev_replay():
    by=defaultdict(list)
    for j in rows(MIX/'valid.metadata.jsonl'):
        if j['artifact'] in ('QN','UN','LP'):by[j['artifact'],j['corpus']].append(j)
    out=[]
    for (a,c),vs in sorted(by.items()):
        n=0
        for j in sorted(vs,key=lambda j:digest(j['pair_id'])):
            b=j['v2_pair'];paths=j['curated_sidecar']['audios'];x,y=map(read,paths)
            ok,e=evidence(a,b['parameters'],x,y,b['measurements'])
            if not ok:continue
            m={k:j[k] for k in ('pair_id','artifact','reference_id','source_group','corpus','domain','parameters','estimated_quality_mean','human_mushra_score','perceived_severity','quality_target_source')}
            desc=('Some of the pitched detail in the upper part loses its ring and takes on a grainier texture.' if a=='UN' else 'A layer of noise follows the sound as it rises and falls. The original sound continues underneath.')
            if a=='LP':desc=LP_DEV[int(digest(j['pair_id'])[:8],16)%len(LP_DEV)]
            out.append(dict(m,paths=paths,source_path=paths[0],parent_sha256=j['source_eligibility']['parent_sha256'],split='valid',condition='mixed_dev_operator_control',evidence=e,description=desc,caption_provenance='evidence_gated_authored_v1',background_hz=0,reference_operators=[],processed_operators=[a],differential_operators=[a]))
            n+=1
            if n==3:break
    return out
def position(m):
    if m['artifact']=='SH' and 'slot' in m and m['split']=='train':return digest(('position',m['reference_id'],m['slot']))
    return digest(('position',m['pair_id']))
def emit(name,ms,blind=False):
    ms=sorted(ms,key=position)
    write(REL/(name+'.jsonl'),(example(m) for m in ms))
    write(REL/(name+'.metadata.jsonl'),ms)
    if blind:write(REL/(name+'.inputs.jsonl'),(example(m,True) for m in ms))
def main():
    data=list(rows(ROOT/'work/rendered.jsonl'));parent=list(rows(PARENT/'release/main.metadata.jsonl'));groups=defaultdict(list)
    for m in data:
        if m['split']=='train' and m['artifact']=='SH':groups[m['reference_id'],m['slot']].append(m)
    slots={k:g for k,g in groups.items() if all(v['evidence']['passed'] for v in g)}
    shared=[annotated(m) for m in data if m['split']=='train' and m['artifact']!='SH' and m['evidence']['passed']]
    shared_id={r['reference_id'] for r in shared if r['artifact']=='none' and r['background_hz']==0}
    # Reuse a common fixed set of unchanged parent examples, without repeating exact identities.
    for a,total in TARGET.items():
        needed=total-(len(slots) if a=='SH' else sum(x['artifact']==a for x in shared))
        candidates=[m for m in parent if m['artifact']==a and not(a=='none' and m['reference_id'] in shared_id)]
        shared.extend(old(m) for m in sorted(candidates,key=lambda j:digest(j['pair_id']))[:needed])
    for arm in ARMS:
        new=[annotated(next(r for r in g if arm in r['arms'])) for g in slots.values()]
        ms=shared+new
        assert Counter(m['artifact'] for m in ms)==TARGET
        emit('train.'+arm,ms)
    valid=[annotated(m) for m in data if m['split']=='valid' and m['evidence']['passed']]+dev_replay()
    emit('valid',valid,True)
    # Model-free paired challenge: each item has one clean reference and one LP+SH output.
    # Link the ordinary differential-SH and pure-LP answers for the other two comparisons.
    lp_by={(j['reference_id'],j['parameters']['cutoff_hz']):j for j in data if j['artifact']=='LP' and j['split']=='valid'}
    mixed=[]
    for j in valid:
        if j['condition']!='sh_shared_lp':continue
        le=lp_by[j['reference_id'],j['background_hz']]
        mixed.append(dict(pair_id=digest(('both',j['pair_id']))[:24],paths=[j['source_path'],j['paths'][1]],reference_id=j['reference_id'],source_group=j['source_group'],corpus=j['corpus'],split='valid',known_operators=['LP','SH'],operator_order=['LP','SH'],perceptual_dominance=None,estimated_quality_mean=None,human_mushra_score=None,shared_lp_sh_pair_id=j['pair_id'],lp_only_pair_id=le['pair_id'],lp_evidence_passed=le['evidence']['passed'],sh_evidence=j['evidence'],lp_evidence=le['evidence'],parameters=j['parameters']))
    write(REL/'diagnostic.mixed.metadata.jsonl',mixed)
    prompt='Reference audio: <audio>\nProcessed audio: <audio>\nDescribe the changes relative to the reference. More than one kind of change may be present.'
    write(REL/'diagnostic.mixed.inputs.jsonl',(dict(messages=[dict(role='user',content=prompt)],audios=m['paths']) for m in mixed))
    write(ROOT/'reports/exclusions.jsonl',(dict(pair_id=m['pair_id'],split=m['split'],condition=m['condition'],reference_id=m['reference_id'],reason='failed_signal_evidence' if not m['evidence']['passed'] else 'matched_slot_failed_in_another_arm',evidence=m['evidence']) for m in data if not m['evidence']['passed'] or (m['split']=='train' and m['artifact']=='SH' and (m['reference_id'],m['slot']) not in slots)))
    print(len(slots),'matched SH slots per training arm;',len(valid),'validation;',len(mixed),'multi-effect controls')
if __name__=='__main__':main()
