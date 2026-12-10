from pilot_io import *
import subprocess,importlib.metadata
def main():
 from vllm import LLM,SamplingParams
 from transformers import AutoTokenizer
 from vllm.sampling_params import GuidedDecodingParams
 old=json.loads((ROOT/'annotations/caption-poc-fast-v3/run/worker-nnn-h100-1-identity.json').read_text())
 assert old['model']['revision']==REV
 hashes={n:filehash(MODEL/n) for n in old['model']['verified_weight_sha256']}
 assert hashes==old['model']['verified_weight_sha256']
 gpu=os.environ['CUDA_VISIBLE_DEVICES']
 free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
 assert free>90000,free
 config=dict(model=str(MODEL),tokenizer=str(MODEL),dtype='float16',max_model_len=3072,max_num_seqs=80,max_num_batched_tokens=8192,gpu_memory_utilization=.90,enable_prefix_caching=True,enforce_eager=True,disable_log_stats=True,seed=20261129)
 model=LLM(**config);tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
 save(W/'work/engine.json',dict(model='Qwen/Qwen3-32B',revision=REV,weights=hashes,config=config,chat_template_sha256=sha(tok.chat_template),nonthinking=True,gpu=gpu,versions={k:importlib.metadata.version(k) for k in ('torch','vllm','transformers')}))
 print('READY',flush=True)
 idle=time.monotonic()
 while not (W/'work/STOP').exists() and time.monotonic()-idle<1800:
  for path in sorted((W/'work/requests').glob('*.jsonl')):
   out=W/'work/responses'/path.name;done=out.with_suffix('.done')
   if done.exists():continue
   rr=list(lines(path));seen={r['rid'] for r in lines(out)} if out.exists() else set()
   assert len({r['rid'] for r in rr})==len(rr)
   pending=[r for r in rr if r['rid'] not in seen];st=time.monotonic()
   for pos in range(0,len(pending),128):
    chunk=pending[pos:pos+128];prompts=[];params=[]
    for r in chunk:
     prompts.append(tok.apply_chat_template(r['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False))
     params.append(SamplingParams(temperature=r['temperature'],top_p=.90 if r['temperature'] else 1,seed=r['seed'],max_tokens=160,guided_decoding=GuidedDecodingParams(json=r['schema'])))
    answers=model.generate(prompts,params,use_tqdm=False)
    with out.open('a') as f:
     for r,o in zip(chunk,answers):
      t=o.outputs[0];f.write(pack(dict(rid=r['rid'],pair_id=r['pair_id'],raw=t.text,finish=t.finish_reason,input_tokens=len(o.prompt_token_ids),output_tokens=len(t.token_ids)))+'\n')
    print(path.stem,pos+len(chunk),len(pending),flush=True)
   save(done,dict(n=len(rr),seconds=time.monotonic()-st));idle=time.monotonic()
  time.sleep(1)
if __name__=='__main__':main()

