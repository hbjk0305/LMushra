import sys, json, math, itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from shared import *
from captions import review
from abx import quality_margin,Pair
from sample import quotas,stream
from extension import render
import pytest,numpy as np,soundfile as sf
def obj(name):return json.loads((W/'audit'/name).read_text())
def test_preservation():
    for name,key in [('index.json','v1_hashes'),('captions.json','source_hashes')]:
        for f,h in obj(name)[key].items():assert digest(f)==h
def test_population_join():
    c=db()
    assert c.execute('select count(*) from p join inputs using(id)').fetchone()[0]==1000000
    assert c.execute('select count(*) from p join captions using(id)').fetchone()[0]==999773
    assert sum(obj('captions.json')['missing'].values())==227
def test_ids_and_duplicates():
    assert obj('distribution.json')['digests'][0]['duplicate_processed']==0
    assert not any(obj('distribution.json')['v1_identity'][0].values())
def test_separation():
    c=db()
    for field in ['g','parenthash','ref']:
        assert not c.execute('select '+field+' from refs where ok group by '+field+' having count(distinct split)>1').fetchone()
    h={r['group'] for r in rows(PG/'manifests/historical_valid_provenance.jsonl')}
    assert not h & {r[0] for r in c.execute("select distinct g from refs where ok and split='train'")}
    hp={r['parent_sha256'] for r in rows(PG/'manifests/historical_valid_provenance.jsonl')}
    assert not hp & {r[0] for r in c.execute("select distinct parenthash from refs where ok")}
def test_identities():
    ids=set()
    for r in rows(W/'manifests/virtual_identities.jsonl'):
        a,b=r['audios'];assert a==b and Path(a).stem==r['reference_id'] and r['pair_id']==sid('identity-v2',r['reference_id']) and r['pair_id'] not in ids
        assert r['estimated_severity']==r['artifact']=='none' and r['residual']==dict(kind='virtual_zero',samples=441000,sample_rate=44100,channels=1,dtype='float64');ids.add(r['pair_id'])
    assert len(ids)==db().execute('select count(*) from refs where ok').fetchone()[0]
def test_existing_energy_and_residual():
    c=db();checked=0
    with (W/'manifests/base_audio_index.jsonl').open('rb') as f:
        for a in ART:
            for sp in ('train','valid'):
                for off, in c.execute('select off from p join refs using(ref,split) where a=? and split=? and ok order by id limit 8',(a,sp)):
                    b=readat(f,off);paths=b['audio_paths']
                    arr=[]
                    for role in ['reference','degraded','residual']:
                        assert digest(paths[role])==b['sha256'][role];wave,sr=sf.read(paths[role]);assert sr==44100 and wave.shape==(441000,);arr.append(wave)
                    x,y,z=arr;assert np.array_equal(y-x,z) and math.isclose(energy(x,y),b['relative_residual_energy'],rel_tol=1e-8);checked+=1
    assert checked==64
def test_gain_and_operators():
    extra=list(rows(W/'manifests/targeted_audio.jsonl'))
    assert len(extra)<136 and len(list((W/'audio').glob('*/*.wav')))==2*len(extra)
    for r in extra:
        a,b=r['audios'];x,sr=sf.read(a);y,sy=sf.read(b);z,sz=sf.read(r['residual'])
        assert sr==sy==sz==44100 and x.shape==y.shape==z.shape==(441000,) and np.array_equal(y-x,z)
        assert abs(y).max()<1 and r['quality_proxy'] is None and r['fp32_relative_energy']>0
        if r['artifact']=='gain_change':
            assert np.array_equal(x*r['parameters']['amplitude_gain'],y)
            assert math.isclose(energy(x,y),r['target_relative_residual_energy'],rel_tol=1e-8)
        if r['artifact']=='QN':assert math.isclose(energy(x,y),r['target_relative_residual_energy'],rel_tol=1e-8)
        if r['artifact']=='LP':assert r['parameters']['stopband_max_db']< -30
def test_groups():
    c=db();seen=set();count=0
    for r in rows(W/'manifests/counterfactual_groups.jsonl'):
        assert r['group_id']==sid('group',r['reference_id']) and r['reference_id'] not in seen;seen.add(r['reference_id'])
        expected={i for i, in c.execute('select id from p where ref=?',(r['reference_id'],))}
        assert {v['pair_id'] for v in r['variants']}==expected;count+=len(expected)
    assert count==c.execute('select count(*) from p join refs using(ref) where ok').fetchone()[0]
def test_sampling():
    pools=[(str(i),str(i%3),'corpus',(i%2,)) for i in range(24)]
    a=lambda:list(itertools.islice(stream(pools,random.Random(11)),48))
    assert a()==a() and len(set(a()[:24]))==24
    for name in ['original_distribution','identity_05','identity_10','identity_20']:
        folder=W/'views/pilots'/name;ids=[r['pair_id'] for r in rows(folder/'train.ids.jsonl')]
        assert len(set(ids))==len(ids)==4000
        actual=Counter(json.loads(r['messages'][1]['content'])['artifact'] for r in rows(folder/'structured.jsonl'))
        assert actual==Counter(obj('sampling_train_4000.json')[name]['exposures'])
def test_caption_rules():
    m={'degradation':{'artifact_type':'LP'},'measurements':{'affected_tf_ratio':.14}}
    assert review('Digitally identical to the reference.',m)[0]=='repair'
    assert review('The sound is noticeably louder.',m)[0]=='review'
    assert review('A low-pass filter was applied.',m)[0]=='reuse'
def test_full_caption_format():
    c=db()
    for sp in ('train','valid'):
        expected={i:(str(V1/r),str(V1/d),t or tech) for i,r,d,t,tech in c.execute('select p.id,t.refpath,t.degpath,c.description,t.technical from p join refs using(ref) join inputs t using(id) left join captions c on c.id=p.id where ok and p.split=?',(sp,))}
        for ref,path in c.execute('select ref,path from refs where ok and split=?',(sp,)):expected[sid('identity-v2',ref)]=(path,path,IDENT)
        for r in rows(W/'views/caption_sft'/(sp+'.jsonl')):
            a,b=r['audios'];i=sid('identity-v2',Path(a).stem) if a==b else Path(b).parent.name
            assert r==row([a,b],expected[i][2]) and expected.pop(i)[:2]==(a,b)
        assert not expected
def test_structured_prompt():
    for r in rows(W/'views/pilots/identity_20/structured.jsonl'):
        assert set(r)=={'messages','audios'} and r['messages'][0]==dict(role='user',content=PROMPT)
        t=json.loads(r['messages'][1]['content']);assert set(t)=={'artifact','description','estimated_severity'}
        assert t['estimated_severity']==('none' if t['artifact']=='none' else None)
@pytest.mark.parametrize('split',['train','valid'])
def test_comparisons(split):
    c=db();lookup={}
    ext=list(rows(W/'manifests/targeted_audio.jsonl'))
    for r in ext:
        if r['split']==split:lookup[r['pair_id']]=Pair(r['pair_id'],r['artifact'],r['reference_id'],r['source_group'],r['domain'],r['corpus'],None,r['relative_residual_energy'],None,None,None)
    for ref,g,d,co in c.execute('select ref,g,domain,corpus from refs where ok and split=?',(split,)):
        i=sid('identity-v2',ref);lookup[i]=Pair(i,'none',ref,g,d,co,None,0,None,None,None)
    def lookup_id(i):
        if i not in lookup:lookup[i]=Pair(*c.execute('select p.id,a,ref,g,domain,corpus,lev,e,q,lo,hi from p join refs using(ref,split) where id=? and split=? and ok',(i,split)).fetchone())
        return lookup[i]
    for sub in ['abx','abx_extended']:
        root=W/'views'/sub;keys={r['trial_id']:r for r in rows(root/(split+'.key.jsonl'))};scores=defaultdict(list);answers=defaultdict(list);seen=set()
        for t in rows(root/(split+'.jsonl')):
            assert set(t)=={'trial_id','a','b','x'};r=keys.pop(t['trial_id']);y=r['answer'];a,b,x=(lookup_id(t[k]) for k in 'abx');m,w=(b,a) if y else (a,b)
            canon=(tuple(sorted((a.id,b.id))),x.id);assert canon not in seen;seen.add(canon)
            assert a.ref==b.ref and x.g!=a.g==b.g and a.dom==x.dom and r['split']==split
            task=r['task']
            if task=='T5':assert (m.a=='none')==(x.a=='none')!=(w.a=='none')
            elif task=='T7':assert m.a==w.a==x.a and quality_margin(m,w,x)>2
            else:assert m.a==x.a!=w.a
            if task in ('T2','T6'):assert 10*math.log10(max(a.e,b.e,x.e)/min(a.e,b.e,x.e))<=2+1e-8
            if task=='T3':assert a.level==b.level!=x.level and 'continuous' not in (a.level,x.level)
            if task=='T4':assert abs(10*math.log10(m.e/x.e))-abs(10*math.log10(w.e/x.e))>=3
            if task=='T6-extension':assert math.isclose(m.e,w.e,rel_tol=1e-7)
            sc=baseline(m.e,w.e,x.e);assert sc==r['energy_only_credit'];scores[task].append(sc);answers[task].append(y)
        assert not keys
        for t,ys in answers.items():assert sum(ys)*2==len(ys)
        for t in ('T2','T6'):
            if t in scores:assert sum(scores[t])*2==len(scores[t])
def test_rankings():
    for sp in ['train','valid']:
        for r in rows(W/'views/relative_quality'/(sp+'.jsonl')):
            assert r['conditional_reference_bands'][0][0]-r['conditional_reference_bands'][1][1]>2 and r['split']==sp
def test_contrastive_separation():
    for r in rows(W/'views/contrastive_caption/train.jsonl'):assert r['positive']!=r['negative'] and r['split']=='train' and r['claim'] and r['positive_evidence']
def test_real_loader():
    s=obj('loader.json');assert s['passed'] and s['all_rows_checked']

def test_inference_inputs_audio_only():
    from pair_inputs import PairInputs
    reader=PairInputs('valid')
    r=next(rows(W/'views/abx/valid.jsonl'));values=reader.trial(r)
    assert len(values)==3 and all(len(pair)==2 and all(w.dtype==np.float32 and w.shape==(441000,) for w in pair) for pair in values)
    forbidden=next(rows(W/'views/pilots/identity_20/train.ids.jsonl'))['pair_id']
    with pytest.raises(KeyError):reader.pair(forbidden)
    reader.close()
def test_grounded_repairs():
    from grounding import evaluate
    m=dict(reference_tonal_peak_mean_contrast_db_before=10,reference_tonal_peak_mean_contrast_db_after=6,selected_tonal_contrast_p95_db_before=8,selected_tonal_contrast_p95_db_after=5,affected_tf_ratio=.05,measured_changed_tf_ratio=.06)
    assert evaluate('There is an increase in tonal contrast.','UN',m,{},'reuse',[])[0]=='repair'
    assert evaluate('There may be an increase in tonal contrast.','UN',m,{},'reuse',[])[0]=='review'
    assert evaluate('Noise affects most of the time-frequency bins.','QN',m,{},'reuse',[])[0]=='repair'
def test_matched_controls():
    c=db()
    for r in rows(W/'manifests/energy_matches.jsonl'):
        a,b=(c.execute('select ref,a,e from p where id=?',(i,)).fetchone() for i in r['pair_ids'])
        assert a[0]==b[0]==r['reference_id'] and a[1]=='UN' and b[1] in ('LP','SH','QN')
        assert math.isclose(abs(10*math.log10(a[2]/b[2])),r['delta_db'],abs_tol=1e-10) and r['delta_db']<=2
def test_validation_panels():
    for d in (W/'views/evaluation').iterdir():
        keys={r['id']:r for r in rows(d/'valid.key.jsonl')}
        for x in rows(d/'valid.jsonl'):
            assert not {'artifact','answer','source_group'} & set(x);k=keys.pop(x.get('case_id',x.get('pair_id')))
            assert db_ref_ok(k['reference_id'],'valid')
        assert not keys
def db_ref_ok(ref,sp):
    c=db()
    try:return bool(c.execute('select 1 from refs where ref=? and split=? and ok',(ref,sp)).fetchone())
    finally:c.close()
def test_review_queue():
    rows_seen=list(rows(W/'views/caption_review_pilot/train.jsonl'))
    assert len(rows_seen)==256 and len({r['pair_id'] for r in rows_seen})==256
    for a in ART:assert len({r['source_group'] for r in rows_seen if r['artifact']==a})==64
    assert all(r['reasons'] and r['human_rating'] is None for r in rows_seen)
