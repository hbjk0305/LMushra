"""Independent release join, waveform, score and actual loader checks."""
import sys,json,itertools,hashlib
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np,soundfile as sf
from select_pool import W,D,lines,write
sys.path.insert(0,str(W/'rubric'))
from prompt import parse_response,build_prompt
def chash(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for x in iter(lambda:f.read(2<<20),b''):h.update(x)
    return h.hexdigest()
def audio(p):
    x,s=sf.read(p,dtype='float64');assert s==44100 and x.shape==(441000,) and np.all(np.isfinite(x)) and abs(x).max()<=1
    return x
def main():
    o=W/'release';valid=list(lines(D/'valid.metadata.jsonl'));valid_groups={v['source_group'] for v in valid};valid_refs={v['reference_id'] for v in valid};valid_parent={v['source_eligibility']['parent_sha256'] for v in valid}
    ids=set();refs={};groups=Counter();fx=defaultdict(list);true=Counter();qcounts=Counter(); hashes={};scores={};counts={}
    for file,n in [('main',2000),('supplement',100)]:
        rr=list(lines(o/(file+'.rubric.jsonl')));mm=list(lines(o/(file+'.metadata.jsonl')));assert len(rr)==len(mm)==n
        seen=set();match=set();classes=Counter()
        for r,m in zip(rr,mm):
            pid=m['pair_id'];a=m['artifact'];ref=m['reference_id'];y=parse_response(r['messages'][1]['content'])
            assert set(r)=={'audios','messages'} and r['messages'][0]=={'role':'user','content':build_prompt()}
            assert len(r['messages'])==2 and r['messages'][1]['role']=='assistant' and y['description']==m['description']
            assert y['degradation_type']==a and y['mushra_score']==int(round(m['estimated_quality_mean'])) and m['human_mushra_score'] is None
            assert pid not in ids and m['source_group'] not in valid_groups and ref not in valid_refs and m['parent_sha256'] not in valid_parent
            assert m['paths']==r['audios'] and Path(r['audios'][0]).stem==ref
            ids.add(pid);classes[a]+=1;seen.add(ref);groups[m['source_group']]+=1
            refpath,degpath=r['audios'];x=audio(refpath);d=audio(degpath)
            if a=='none':assert refpath==degpath and np.array_equal(x,d) and y['mushra_score']==100
            else:assert refpath!=degpath and not np.array_equal(x,d) and Path(degpath).parent.name==pid
            if file=='supplement':
                assert m['quality_target_source']=='experimental_extrapolation' and m['extrapolation']['human_mushra_score'] is None
                assert np.array_equal(d-x,audio(m['residual_path']))
                for key,path in [('reference',refpath),('degraded',degpath),('residual',m['residual_path'])]:
                    assert chash(path)==m['sha256'][key]
                p=m['extrapolation'];lo,hi=p['calibrated_range'];assert (y['mushra_score']<lo or y['mushra_score']>hi) and abs(y['mushra_score']-p['inverse_roundtrip'])<1e-8
            else:
                assert m['parent_metadata']['pair_id']==pid
                if a!='none':
                    b=m['parent_metadata']['v2_pair'];e=audio(b['audio_paths']['residual']);assert np.array_equal(d-x,e)
            assert m['rubric_quality_category']==('Bad','Poor','Fair','Good','Excellent')[min(y['mushra_score']//20,4)]
            key=(file,a,m['rubric_quality_category'])
            if len(fx[key])<2:fx[key].append(r)
            qcounts[key]+=1
        refs[file]=seen;counts[file]=dict(classes)
    assert not refs['main']&refs['supplement']
    assert counts['main']=={'LP':450,'SH':450,'UN':450,'QN':450,'none':200}
    assert qcounts['supplement','SH','Excellent']==20 and all(qcounts['supplement',a,'Bad']==20 for a in ('LP','SH','UN','QN'))
    fixture=[r for v in fx.values() for r in v];write(W/'work/loader_fixture.jsonl',fixture)
    result=dict(training_pairs=len(ids),source_groups=len(groups),counts=counts,main_supplement_reference_overlap=0,development_source_group_overlap=0,development_parent_hash_overlap=0,development_reference_overlap=0,categories={'/'.join(k):v for k,v in qcounts.items()},files={p.name:chash(p) for p in sorted(o.glob('*.jsonl'))},loader_fixture_count=len(fixture))
    (W/'reports/verification.json').write_text(json.dumps(result,indent=2)+'\n')
    (o/'SHA256SUMS').write_text(''.join(f'{h}  {k}\n' for k,h in result['files'].items()))
    print('Verified rows',len(ids),'loader fixture',len(fixture))
def loader():
    import importlib.util,torch
    from types import SimpleNamespace
    from swift.dataset import load_dataset
    from swift.template.vision_utils import load_audio
    p=W/'work/loader_fixture.jsonl';fixture=list(lines(p))
    ds,val=load_dataset([str(p)],split_dataset_ratio=0,num_proc=1,shuffle=False,strict=True,load_from_cache_file=False,use_hf=True)
    assert len(ds)==len(fixture) and val is None
    plug=W.parents[1]/'annotations/description-poc-v1/training_contract/scripts/dac_plugin.py'
    spec=importlib.util.spec_from_file_location('curated_dac_plugin',plug);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    template=object.__new__(mod.DacQwenTemplate);template.processor=SimpleNamespace(pad_token_id=0);template.mode='train';template.padding_side='right';template.padding_free=False;template.use_megatron=False;template.sequence_parallel_size=1
    for j,r in enumerate(fixture):
        got=ds[j];assert got['audios']==r['audios'] and got['messages']==r['messages']
        xx=[np.asarray(load_audio(path,sampling_rate=44100),dtype='f4') for path in r['audios']]
        assert all(x.shape==(441000,) for x in xx)
        assert np.array_equal(*xx)==(r['audios'][0]==r['audios'][1])
        feat=[torch.from_numpy(x.copy()) for x in xx];co=template._data_collator([dict(input_ids=[1,2],labels=[-100,2],input_features=feat)])
        assert all(torch.equal(co['input_features'][i,0],x) for i,x in enumerate(feat))
    (W/'reports/loader.json').write_text(json.dumps({'pairs':len(fixture),'loader':'ms-swift / DacQwenTemplate','reference_first':True,'passed':True})+'\n')
if __name__=='__main__':loader() if '--loader' in sys.argv else main()
