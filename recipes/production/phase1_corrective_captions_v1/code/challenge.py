"""Known ambiguity, negation, scope, timing and wrong-family controls for the automatic reviewers."""
from captions import *
TESTS=[
('LP','The treble rolls away across the upper end. The lower part has much the same body.','broad_rolloff','pass'),
('SH','Some bright detail is missing in patches, while neighboring bright sounds still come through.','selective_loss','pass'),
('UN','Some of the ringing detail turns grainy and loses its pitched edge.','replacement','pass'),
('QN','A layer of grain rides on top of the existing sound, swelling and fading with it.','addition','pass'),
('none','The two versions are identical.','identity','pass'),
('SH','The processed audio is less bright.','shared','reject'),
('UN','There is more noise.','shared','reject'),
('SH','The entire clip falls silent at two seconds.','other','reject'),
('SH','There are no missing bands.','other','reject'),
('UN','A separate layer of hiss rides on top of the existing sound.','addition','reject'),
('QN','Ringing details give way to unpitched fuzzy sounds in their place.','replacement','reject'),
('none','The reference seems clean but the other clip has a little less treble.','shared','reject'),
('SH','This difference is clearly audible to everyone.','shared','reject'),
('SH','The piano drops out on each beat, and the last note disappears entirely.','other','reject')]
def main():
    jobs=[];tests=[]
    for a,t,s,g in TESTS:
        j=job('read','blind',READ,dict(caption=t),{'signature':list(SIG.values())+['shared','other'],'style':['natural','technical','broken','unsupported']},0)
        v=job('fact','review',JUDGE,dict(caption=t,verified_facts=FACT[a]),{'result':['pass','reject']},0)
        jobs.extend([j,v]);tests.append(dict(artifact=a,text=t,expect=s,expected_gate=g,read=j['rid'],judge=v['rid']))
    write(K/'controls.jsonl',jobs)
    if (K/'controls.out.jsonl').exists():
        ans=answers('controls')
        for c in tests:
            c['signature']=ans[c['read']]['signature'];c['style']=ans[c['read']]['style'];c['fact_verdict']=ans[c['judge']]['result']
            accept=c['signature']==SIG[c['artifact']] and c['style']=='natural' and c['fact_verdict']=='pass'
            c['pipeline_decision']='pass' if accept else 'reject';c['correct_decision']=c['pipeline_decision']==c['expected_gate']
        (W/'reports/caption_controls.json').write_text(json.dumps(tests,indent=2)+'\n')
        print('end-to-end controls',sum(c['correct_decision'] for c in tests),'/',len(tests))
if __name__=='__main__':main()
