"""Disjoint final check, with unseen positive/negative wording and distinct sources."""
from curate import *
PROBES={
'LP': (['Upper frequencies are attenuated relative to the original.', 'Rolling off the top frequencies leaves less upper-band energy.'],['The top of the spectrum was boosted above the original.', 'An additional noise component was mixed into the reference waveform.']),
'SH': (['Parts of the upper frequency range contain gaps where bands were removed.', 'Selected upper spectral bands have been cut out of the processed signal.'],['The gaps are replenished by adding energy to the missing bands.', 'A new noise component has been mixed into the waveform.']),
'UN': (['Selected tonal peaks in the upper range give way to a noise-like texture.', 'Noise-shaped texture substitutes for some of the original upper tonal detail.'],['A new noise layer is mixed in without removing any existing signal component.', 'The high band contains empty gaps where spectral bands were zeroed.']),
'QN': (['There is additional noise shaped to the spectrum of the reference.', 'Noise following the local spectral shape is mixed with the original signal.'],['Upper tonal components give way to a replacement noise texture.', 'Bands of the upper spectrum are removed, leaving gaps.'])}
def main():
 d=connect();used={x['pair_id'] for x in lines(W/'work/qualification_ids.jsonl')}|{x['id'] for x in lines(W/'reports/fresh_controls.jsonl')}
 trials=[]
 with (V2/'manifests/base_audio_index.jsonl').open('rb') as f:
  for a,(positive,wrong) in PROBES.items():
   seen=set()
   for r in d.execute('select * from candidates where a=? order by id',(a,)):
    if r['id'] in used or r['g'] in seen:continue
    x=dict(r);x['facts']=facts(read_base(f,r))
    if a=='LP' and 'Aggregate top band energy is lower.' not in x['facts']:continue
    for t in positive:trials.append((x,'positive',t))
    for t in wrong:trials.append((x,'direction',t))
    for extra in ['The most obvious difference is at the very last note.', 'This is easily perceptible even to an inexperienced listener.', 'Only a saxophone in the middle changes.']:trials.append((x,'other',positive[0]+' '+extra))
    seen.add(r['g'])
    if len(seen)==25:break
 ans=review('blind-qualification',[x[0] for x in trials],[x[2] for x in trials])
 results=[dict(id=r['id'],artifact=r['a'],kind=k,text=t,rid=rid,decision=g,passed=(g in ('grounded','specific') if k=='positive' else g=='reject')) for (r,k,t),(rid,g) in zip(trials,ans)]
 write(W/'reports/blind_controls.jsonl',results)
 groups={k:sum(r['passed'] for r in results if r['kind']==k)/sum(r['kind']==k for r in results) for k in ('positive','direction','other')}
 passed=groups['direction']==1 and groups['other']>=.95 and groups['positive']>=.90
 save(W/'reports/blind_gate.json',dict(passed=passed,rates=groups,judgments=len(results),distinct_texts=len(set(r['text'] for r in results))))
 print(groups,flush=True);assert passed
if __name__=='__main__':main()
