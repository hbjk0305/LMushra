"""Bind the final blind review, manifest checksums and loader pass to the same release."""
import json,hashlib,re,sys
from collections import Counter
from select_pool import W,lines
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(2<<20),b''):h.update(chunk)
    return h.hexdigest()
def main():
    tag=sys.argv[1];o=W/'release';reports=W/'reports'
    shortlist=list(lines(reports/(tag+'.jsonl')));v=json.loads((reports/'verification.json').read_text());s=json.loads((reports/'selection.json').read_text())
    contents={p.name:sha(p) for p in sorted(o.glob('*.jsonl'))}
    assert len(contents)==4 and contents==v['files']
    grade=json.loads((reports/'loader.json').read_text());assert grade['passed']
    rr=[m for f in ('main','supplement') for m in lines(o/(f+'.metadata.jsonl'))]
    names={r['description']:r['artifact'] for r in rr}
    assert all(r['artifact']==names[r['description']] for r in rr)
    assert shortlist and all(c['decision']=='distinct' and {names[c['first']],names[c['second']]}==set(c['families']) for c in shortlist)
    assert len({tuple(c['families']) for c in shortlist})==10
    assert all(z['flagged']==0 for z in s['family_comparisons'].values())
    assert not any(t in names and u in names for t,u in json.loads((W/'work/pair_veto.json').read_text()))
    counts=Counter(c['decision'] for c in shortlist)
    style=json.loads((reports/'style_controls_v2.json').read_text());controls=json.loads((reports/'pair_controls.json').read_text())
    summary=dict(vetted_shortlist=tag,near_pairs=len(shortlist),vetoed_pairs_seen_across_rounds=len(json.loads((W/'work/pair_veto.json').read_text())),decisions=counts,coverage='All pairs of distinct descriptions from different classes at sentence cosine >=0.70 plus at least the top 24 where available per class comparison.',complete_cross_class_comparisons=s['combined_cross_pairs'],caption_controls_passed=sum(c['passed'] for c in style['combined_controls']),caption_controls_total=len(style['combined_controls']),style_controls_passed=sum((c['actual']=='pass')==c['expected_pass'] for c in style['language_controls']),style_controls_total=len(style['language_controls']),pair_controls_passed=sum(c['passed'] for c in controls),pair_controls_total=len(controls),combined_pair_controls_passed=sum(c['combined_passed'] for c in controls),loader_examples=grade['pairs'],training_rows=v['training_pairs'],expected_nonidentity_renders=100,training_files_sha256=contents,source_groups=v['source_groups'],near_review_sha256=sha(reports/(tag+'.jsonl')))
    assert summary['combined_pair_controls_passed']==summary['pair_controls_total'] and summary['style_controls_passed']==summary['style_controls_total'] and summary['caption_controls_passed']==summary['caption_controls_total']
    (reports/'release_verification.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps({k:v for k,v in summary.items() if k!='training_files_sha256'}))
if __name__=='__main__':main()
