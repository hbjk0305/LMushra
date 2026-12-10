from common import *
import importlib.util,torch
from types import SimpleNamespace
from swift.dataset import load_dataset
from swift.template.vision_utils import load_audio
if __name__=='__main__':
    fixture=ROOT/'work/loader_fixture.jsonl';rs=list(rows(fixture))
    ds,v=load_dataset([str(fixture)],split_dataset_ratio=0,num_proc=1,shuffle=False,strict=True,load_from_cache_file=False,use_hf=True)
    assert v is None and len(ds)==len(rs)
    plug=PROJECT/'annotations/description-poc-v1/training_contract/scripts/dac_plugin.py'
    spec=importlib.util.spec_from_file_location('pilot_dac',plug);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    t=object.__new__(mod.DacQwenTemplate);t.processor=SimpleNamespace(pad_token_id=0);t.mode='train';t.padding_side='right';t.padding_free=False;t.use_megatron=False;t.sequence_parallel_size=1
    for i,m in enumerate(rs):
        assert ds[i]['messages']==m['messages'] and ds[i]['audios']==m['audios']
        xx=[torch.tensor(np.array(load_audio(p,sampling_rate=44100),dtype='f4',copy=True)) for p in m['audios']]
        assert all(x.shape==(441000,) for x in xx) and torch.equal(*xx)==(m['audios'][0]==m['audios'][1])
        got=t._data_collator([dict(input_ids=[1,2],labels=[-100,2],input_features=xx)])['input_features']
        assert all(torch.equal(got[j,0],x) for j,x in enumerate(xx))
    (ROOT/'reports/loader.json').write_text(json.dumps(dict(passed=True,pairs=len(rs),plugin_sha256=sha(plug),schema='messages/audios; two JSON target fields',backend='strict ms-swift dataset loader, 44.1 kHz decoder, DAC collator; no optimizer or model invocation'),indent=2))
    print(len(rs),'loader fixtures passed')
