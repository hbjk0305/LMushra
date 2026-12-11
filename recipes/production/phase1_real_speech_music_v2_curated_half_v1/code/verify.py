"""Independent scan of both published shapes and a real ms-swift / DAC smoke."""
from pilot_io import *
from collections import Counter
from itertools import zip_longest
import sqlite3
def check():
 d=sqlite3.connect(W/'work/build.sqlite')
 out=W/'candidate';ids={};counts=Counter();fixture=[]
 known={x['reference_id']:x for x in lines(V2/'manifests/source_eligibility.jsonl') if x['eligible'] and x['split']=='train'}
 excluded={x['source_group'] for x in lines(V2/'manifests/source_eligibility.jsonl') if x['split']=='valid'}
 prompt=next(lines(V2/'views/caption_sft/train.jsonl'))['messages'][0]
 for m,s in zip_longest(lines(out/'train.metadata.jsonl'),lines(out/'train.unique.jsonl')):
  a=m['artifact'];i=m['pair_id'];assert i not in ids and m['source_group'] not in excluded and known[m['reference_id']]['source_group']==m['source_group']
  assert set(s)=={'messages','audios'} and s['messages']==[prompt,dict(role='assistant',content=m['description'])] and s['audios']==m['audios']
  r,p=s['audios'];assert (a=='none')==(r==p) and ((a=='none' and m['estimated_quality_mean']==100 and m['quality_target_source']=='exact_identity_convention') or (a in ART and Path(p).parent.name==i and m['mapping_id'].endswith('/'+a) and m['quality_target_source']=='odaq_mapped_proxy'))
  assert m['human_mushra_score'] is None and m['estimated_quality_loss_proxy']==100-m['estimated_quality_mean']
  ids[i]=(a,sha(pack(s)));counts[a]+=1
  if counts[a]<=4:fixture.append(s)
 assert counts=={**dict.fromkeys(ART,105786),'none':25872};write(W/'work/loader_fixture.jsonl',fixture)
 exposures=Counter();total=Counter()
 for it,row in zip_longest(lines(out/'train.epoch0.ids.jsonl'),lines(out/'train.epoch0.jsonl')):
  i=it['pair_id'];a,h=ids[i];assert h==sha(pack(row));exposures[i]+=1;total[a]+=1
 assert len(exposures)==449016 and total=={**dict.fromkeys(ART,105786),'none':47016}
 assert all(n==1 or ids[i][0]=='none' and n==2 for i,n in exposures.items())
 save(W/'reports/manifest_checks.json',dict(unique=counts,exposures=total,identities_twice=sum(n==2 for n in exposures.values()),input_schema_and_order=True,source_separation=True))
def loader():
 import importlib.util
 import numpy as np,torch
 from types import SimpleNamespace
 from swift.dataset import load_dataset
 from swift.template.vision_utils import load_audio
 p=W/'work/loader_fixture.jsonl';rows=list(lines(p))
 ds,val=load_dataset([str(p)],split_dataset_ratio=0,num_proc=1,shuffle=False,strict=True,load_from_cache_file=False,use_hf=True)
 assert len(ds)==len(rows) and val is None
 plugin=ROOT/'annotations/description-poc-v1/training_contract/scripts/dac_plugin.py'
 spec=importlib.util.spec_from_file_location('curated_dac_plugin',plugin);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 template=object.__new__(mod.DacQwenTemplate);template.processor=SimpleNamespace(pad_token_id=0);template.mode='train';template.padding_side='right';template.padding_free=False;template.use_megatron=False;template.sequence_parallel_size=1
 for j,row in enumerate(rows):
  got=ds[j];assert got['audios']==row['audios'] and got['messages']==row['messages']
  waves=[np.asarray(load_audio(k,sampling_rate=44100),dtype='f4') for k in row['audios']]
  assert all(w.shape==(441000,) and np.isfinite(w).all() for w in waves)
  assert np.array_equal(*waves)==(row['audios'][0]==row['audios'][1])
  feat=[torch.from_numpy(w.copy()) for w in waves];co=template._data_collator([dict(input_ids=[1,2],labels=[-100,2],input_features=feat)])
  assert all(torch.equal(co['input_features'][k,0],v) for k,v in enumerate(feat))
 save(W/'reports/loader.json',dict(pairs=len(rows),actual_loader='ms-swift / DacQwenTemplate',reference_first=True))
if __name__=='__main__':
 import sys
 loader() if '--loader' in sys.argv else check()
