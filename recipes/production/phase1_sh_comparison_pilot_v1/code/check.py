from common import *
from collections import Counter,defaultdict
from functools import lru_cache
import soundfile as sf,sys,re
REL=ROOT/'release'
def norm(t):return ' '.join(re.findall(r'\w+',t.lower()))
@lru_cache(maxsize=16)
def wav(p):
    a,sr=sf.read(p,always_2d=True)
    assert a.shape==(441000,1) and sr==44100 and np.isfinite(a).all() and abs(a).max()<1
    return a
def check():
    parent={j['pair_id']:j for j in rows(PARENT/'release/main.metadata.jsonl')}
    dev={j['pair_id']:j for j in rows(MIX/'valid.metadata.jsonl')}
    valid=list(rows(REL/'valid.metadata.jsonl'));rids={};captions=defaultdict(set);positions=[];stats={};checked=set();physical={};coverage={}
    files=['train.'+a for a in ARMS]+['valid']
    fixtures={}
    for f in files:
        ms=list(rows(REL/(f+'.metadata.jsonl')));samples=list(rows(REL/(f+'.jsonl')));assert len(ms)==len(samples) and len({m['pair_id'] for m in ms})==len(ms)
        assert len({tuple(m['paths']) for m in ms})==len(ms)
        tags=[];digits=0
        for m,row in zip(ms,samples):
            pid=m['pair_id'];a=m['artifact'];cond=m['condition'];r,y=m['paths']
            assert row==example(m) and row['messages'][0]['content'].count('<audio>')==2 and not any(s in PROMPT for s in ('/scratch/','estimated_quality_mean','mushra_score'))
            target=json.loads(row['messages'][1]['content']);assert set(target)=={'degradation_type','description'} and target['degradation_type']==a
            assert target['description'] and all(t not in target['description'] for t in ('/scratch/','MUSHRA','kHz'))
            captions[a].add(norm(m['description']));prev=rids.setdefault(pid,(a,r,y,m['description']));assert prev==(a,r,y,m['description'])
            if f!='valid' and cond!='curated_main_replay' and a=='SH':tags.append((m['reference_id'],m['slot'],m['description']))
            else:tags.append(pid)
            if cond=='curated_main_replay':
                par=parent[pid];assert par['description']==m['description'] and par['paths']==m['paths'] and par['artifact']==a
            elif cond=='mixed_dev_operator_control':
                assert dev[pid]['curated_sidecar']['audios']==m['paths'] and dev[pid]['artifact']==a
            if cond in ('sh_only','sh_shared_lp'):
                p=m['parameters']; assert m['estimated_quality_mean'] is None and m['evidence']['passed'] and m['evidence']['changing_active_bands']>=2
                assert (r!=m['source_path'])==(cond=='sh_shared_lp') and m['differential_operators']==['SH']
                if pid not in checked:
                    assert sha(m['mask_path'])==m['mask_sha256']
                    with np.load(m['mask_path']) as z:
                        shape=tuple(z['shape']);mask=np.unpackbits(z['packed'],axis=1,count=shape[1]);assert mask.shape==shape
                        assert not mask[:,np.fft.rfftfreq(2048,1/44100)<p['start_hz']].any()
            if cond=='lp_only':assert m['estimated_quality_mean'] is None and m['evidence']['passed'] and r==m['source_path']
            if pid not in checked:
                x=wav(r);d=wav(y);assert np.array_equal(x,d)==(a=='none') and (r==y)==(a=='none')
                assert np.array_equal(x.astype('f4'),d.astype('f4'))==(a=='none')
                if a=='none':assert m['estimated_quality_mean']==100
                for path in (r,y):
                    if ROOT/'audio' in Path(path).parents and path not in physical:physical[path]=sha(path)
                if 'relative_residual_energy' in (m.get('evidence') or {}) and cond.startswith('sh_'):
                    assert np.isclose(float(((d-x)**2).sum()/(x*x).sum()),m['evidence']['relative_residual_energy'],rtol=1e-10,atol=1e-17)
                checked.add(pid)
            fixtures.setdefault((f,a,cond,m['background_hz']),row)
        stats[f]=dict(n=len(ms),classes=dict(Counter(m['artifact'] for m in ms)),conditions=dict(Counter(m['condition'] for m in ms)),refs=len({m['reference_id'] for m in ms}),groups=len({m['source_group'] for m in ms}),parent_reused=sum(m['condition']=='curated_main_replay' for m in ms))
        if f!='valid':
            assert Counter(m['artifact'] for m in ms)==TARGET;positions.append(tags)
            for key in ('reference_id','parent_sha256','source_group'):
                dv={j['source_eligibility']['parent_sha256'] if key=='parent_sha256' else j[key] for j in dev.values()}
                assert not {m[key] for m in ms}&dv
    assert all(t==positions[0] for t in positions)
    for a in CLASSES:
        for b in CLASSES:
            if a!=b:assert not captions[a]&captions[b]
    blind=list(rows(REL/'valid.inputs.jsonl'));assert blind==[example(m,True) for m in valid]
    mixes=list(rows(REL/'diagnostic.mixed.metadata.jsonl'));inputs=list(rows(REL/'diagnostic.mixed.inputs.jsonl'))
    assert len(inputs)==len(mixes) and len({m['pair_id'] for m in mixes})==len(mixes)
    for m,row in zip(mixes,inputs):
        assert m['perceptual_dominance'] is None and m['estimated_quality_mean'] is None and m['pair_id'] not in checked
        assert m['known_operators']==['LP','SH'] and len(row['messages'])==1 and row['audios']==m['paths']
        sh=rids[m['shared_lp_sh_pair_id']];assert sh[0]=='SH' and sh[2]==m['paths'][1] and sh[1]!=m['paths'][0]
    paths=sorted((ROOT/'audio').rglob('*.wav'));allhashes={str(p):physical.get(str(p)) or sha(p) for p in paths};assert len(allhashes)==len(set(allhashes.values()))==882
    stats.update(new_wavs=len(paths),new_wave_bytes=sum(p.stat().st_size for p in paths),new_wavs_used_singlelabel=len(physical),mixed_diagnostic=len(mixes),distinct_scored_pairs=len(checked),cross_class_exact_caption_duplicates=0,full_dev_source_overlap=0)
    (ROOT/'reports/validation.json').write_text(json.dumps(stats,indent=2))
    write(ROOT/'reports/audio_checksums.jsonl',(dict(path=p,sha256=h) for p,h in allhashes.items()))
    write(ROOT/'work/loader_fixture.jsonl',fixtures.values());print(json.dumps(stats['train.combined']),stats['valid'],len(fixtures),'loader cases')
if __name__=='__main__':check()
