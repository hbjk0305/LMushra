"""Second pass checks directional and coverage claims against the indexed signal evidence."""
from shared import *
def evaluate(d,a,m,params,prior,flags):
    if prior=='repair':return prior,flags,{}
    d=d.lower().replace('–','-').replace('‑','-')
    flags=set(flags);proof={};errors=[]
    if a in ('UN','SH') and 'frequency_scope' in flags and not re.search(r'\b(?:low|lower|mid|bass)',d):
        if (params.get('crossover_hz') or params.get('start_hz') or 0)>=3000:flags.remove('frequency_scope')
    for sentence in re.split(r'(?<=[.!?])\s+',d):
        hedge=re.search(r'\b(?:may|might|possibly|possible|uncertain|potential|perhaps|suggest\w*|appears?|seems?|not|no)\b',sentence)
        up=re.search(r'\b(?:increase|enhancement|boost) in tonal contrast\b|\btonal contrast (?:is |was |has )?(?:increased|heightened)\b',sentence)
        down=re.search(r'\b(?:reduction|decrease) in tonal contrast\b|\btonal contrast (?:is |was |has )?(?:reduced|decreased)\b',sentence)
        if a=='UN' and bool(up)!=bool(down):
            delta=[m.get(k+'_after',0)-m.get(k+'_before',0) for k in ('reference_tonal_peak_mean_contrast_db','selected_tonal_contrast_p95_db') if m.get(k+'_after') is not None and m.get(k+'_before') is not None]
            if len(delta)==2 and (max(delta)<-.25 if up else min(delta)>.25):
                flags.add('tonal_contrast_direction');proof['two_tonal_contrast_changes_db']=delta
                if not hedge and not re.search(r'perceived|in (some|certain|specific|a few)|at times|locally',sentence):errors.append('tonal_contrast_direction')
        major=re.search(r'(?:majority|most|more than half|over half) of (?:all |the )?(?:analyzed |measured |selected )?time[- ]frequency (?:cells|bins|regions|content|plane)',sentence)
        minor=re.search(r'(?:minority|less than half|under half) of (?:all |the )?(?:analyzed |measured )?time[- ]frequency (?:cells|bins|regions|content|plane)',sentence)
        if major or minor:
            fractions=[m.get('affected_tf_ratio'),m.get('measured_changed_tf_ratio')]
            if all(x is not None for x in fractions) and (max(fractions)<.45 if major else min(fractions)>.55):
                flags.add('tf_fraction_direction');proof['selection_and_magnitude_change_ratios']=fractions
                if not hedge and re.search(r'time[- ]frequency (cells|bins)',sentence):errors.append('tf_fraction_direction')
        if re.search(r'(?:most of|majority of|large portion of|much of|half of|unevenly distributed|most noticeable|at around|detectable)',sentence):
            flags.add('extent_or_detection_needs_review')
    return ('repair' if errors else 'review' if flags else 'reuse'),sorted(flags),proof
def main():
    c=db();start=time.monotonic();allstats=Counter();changed=Counter();reasons=Counter()
    with (W/'manifests/base_audio_index.jsonl').open('rb') as base:
        # Cached integer offsets link two independently ordered manifests by stable ID.
        offsets=dict(c.execute('select id,off from p'))
        for sp in ('train','valid'):
            with (W/'manifests'/('caption_grounding_delta_'+sp+'.jsonl')).open('w') as out:
                for r in rows(W/'manifests'/('caption_audit_'+sp+'.jsonl')):
                    i=r['pair_id'];b=readat(base,offsets[i]);prior=r['v2_action'];flags=r['reasons']
                    act,new,proof=evaluate(r['original_text'],b['artifact'],b['measurements'],b['parameters'],prior,flags)
                    reasons.update(new);allstats[sp+'|'+act]+=1
                    if (act,new)==(prior,flags):continue
                    chosen=r['original_text'] if act=='reuse' else b['technical']
                    c.execute('update captions set action=?,flags=?,description=? where id=?',(act,pack(new),chosen,i))
                    put(out,dict(pair_id=i,v2_action=act,reasons=new,evidence=proof,selected_text=chosen,changed_fields=[] if act=='reuse' else ['description']))
                    changed[prior+'->'+act]+=1
            c.commit()
    save('audit/grounding.json',dict(actions=allstats,changes=changed,flag_counts=reasons,seconds=time.monotonic()-start))
if __name__=='__main__':main()

