"""Single-purpose language review; separates fluency from the blind semantic signature."""
import sys,json
from captions import W,K,job,write,lines,answers
from challenge import TESTS
from claim_scope import grounded_contrast
INSTRUCTION="""You are a copy editor. Judge only whether the sentence is grammatical, ordinary English suitable for a short audio comparison. Answer pass for a fluent statement someone could use to compare two recordings, even if it is brief. 'The two versions are identical.' and 'Some bright detail is missing in patches, while other bright sounds still come through.' are grammatical everyday prose. Words like treble, grain, pitch, ties and ringing are ordinary audio vocabulary. Answer reject for a visibly broken sentence, article error, a parameter listing, a technical measurement report or unexplained algorithm jargon. 'The sound has a absence in bins after ISTFT' is a reject. Do not try to identify an effect or estimate audibility in this task. Return only the JSON result."""
STYLE_FIXTURES=[('The two tracks is same sounding.',False),('The processed signal displays reduced mean log energy in retained STFT bins.',False),('The processed one has a absence in treble.',False),('The second clip has an extra grainy layer.',True),('Some spots in the upper detail are thin while the rest still has its edge.',True),('The top sounds rolled off but the body is still there.',True),('Some of the ringing tones lose their definition, turning fuzzy.',True),('The sound underneath is still there, with a hiss that follows it.',True)]
def req(t):return job('plain-style-v2','blind',INSTRUCTION,{'caption':t},{'result':['pass','reject']},0)
def main():
    tests=[(t,True) for a,t,_,expected in TESTS if expected=='pass']+STYLE_FIXTURES
    cs=[r['text'] for r in lines(K/'candidates.jsonl')];texts=sorted(set(cs+[t for a,t,s,g in TESTS]+[t for t,_ in tests]))
    write(K/'styles.jsonl',[req(t) for t in texts])
    if (K/'styles.out.jsonl').exists():
        vals=answers('styles')
        first=json.loads((W/'reports/caption_controls.json').read_text());controls=[]
        for item in first:
            style=vals[req(item['text'])['rid']]['result'];ok=grounded_contrast(item['artifact'],item['text']) and item['signature']=={'LP':'broad_rolloff','SH':'selective_loss','UN':'replacement','QN':'addition','none':'identity'}[item['artifact']] and item['fact_verdict']=='pass' and style=='pass'
            controls.append(dict(item,style_v2=style,final_decision='pass' if ok else 'reject',passed=(item['expected_gate']=='pass')==ok))
        styles=[dict(text=t,expected_pass=expected,actual=vals[req(t)['rid']]['result']) for t,expected in tests]
        (W/'reports/style_controls_v2.json').write_text(json.dumps(dict(combined_controls=controls,language_controls=styles),indent=2)+'\n')
        print('combined',sum(r['passed'] for r in controls),'/',len(controls),'style',sum((r['actual']=='pass')==r['expected_pass'] for r in styles),'/',len(styles))
if __name__=='__main__':main()
