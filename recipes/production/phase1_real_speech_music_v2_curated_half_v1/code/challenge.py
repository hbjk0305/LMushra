"""One frozen post-development challenge, separate IDs and wording. Fail closed."""
from curate import *
CASES={
 'LP':('Relative to the reference, the top of the frequency spectrum rolls off.', 'The process is adding a noise floor shaped around the spectrum of the original signal.'),
 'SH':('There are gaps where selected upper bands have been removed from the signal.', 'Locally shaped noise has taken the place of selected upper tonal peaks.'),
 'UN':('Within selected upper bands, noise-like detail takes the place of the original tonal structure.', 'Sections of the upper spectrum have been cut out altogether to create spectral gaps.'),
 'QN':('An extra layer of noise follows the spectrum of the original sound.', 'An upper-frequency cutoff is responsible for rolling off the top end of the signal.')}
def main():
 d=connect();trainpilot={r['pair_id'] for r in lines(W/'work/qualification_ids.jsonl')}
 trials=[]
 with (V2/'manifests/base_audio_index.jsonl').open('rb') as f:
  for a,(pos,wrong) in CASES.items():
   picked=0
   for r in d.execute('select * from candidates where a=? order by sortkey desc limit 100',(a,)):
    if r['id'] in trainpilot:continue
    x=dict(r);x['facts']=facts(read_base(f,r))
    for k,t in [('positive',pos),('direction',wrong),('time',pos+' The effect starts halfway through the excerpt.'),('content',pos+' A flute passage has become harsh.'),('hearing',pos+' Even an untrained listener immediately hears this.'),('generic','The processed and reference recordings have different overall characteristics.')]:
     trials.append((x,k,t))
    picked+=1
    if picked==25:break
  grades=review('fresh-controls',[x[0] for x in trials],[x[2] for x in trials])
 results=[dict(id=r['id'],artifact=r['a'],kind=k,text=t,rid=rid,verdict=g,passed=(g in ('grounded','specific') if k=='positive' else g=='reject')) for (r,k,t),(rid,g) in zip(trials,grades)]
 write(W/'reports/fresh_controls.jsonl',results);scores={}
 for key in ['direction','positive','other']:
  t=[r for r in results if r['kind']==key or key=='other' and r['kind'] not in ('positive','direction')]
  scores[key]=sum(r['passed'] for r in t)/len(t)
 passed=scores['direction']==1 and scores['positive']>=.9 and scores['other']>=.95
 save(W/'reports/fresh_gate.json',dict(scores=scores,passed=passed,pairs=100,judgments=len(results),unique_control_captions=len(set(r['text'] for r in results))))
 print(scores,flush=True);assert passed,'fresh challenge failed'
if __name__=='__main__':main()
