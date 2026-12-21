"""Capture real stock decode states. TP1 emits a hidden capture-compatible capture; TP2 preserves actual batch shapes."""
import argparse,json,os,time
from pathlib import Path
from collections import Counter
from lighthead.utils.common import write,csvwrite
from .contract import preflight
from .workload import CAPTURE_PROMPTS,prompts,tokenize

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--tp',type=int,choices=[1,2],default=1);p.add_argument('--batch-sizes',type=int,nargs='+',default=None);p.add_argument('--tokens',type=int,default=128);p.add_argument('--max-per-wave',type=int,default=None);p.add_argument('--waves-per-shape',type=int,default=4);p.add_argument('--prompts',type=Path);p.add_argument('--seed',type=int,default=1350000);p.add_argument('--sample-k',type=int,default=20);p.add_argument('--temperature',type=float,default=.6);p.add_argument('--top-p',type=float,default=.95);p.add_argument('--gpu-memory-utilization',type=float,default=.80);p.add_argument('--kv-cache-memory-bytes',type=int,default=4294967296);p.add_argument('--linear-backend',choices=['marlin','humming'],default='marlin');a=p.parse_args()
    a.model=a.model.resolve();a.out=a.out.resolve();c=preflight(a.model);n,d=c['vocab_size'],c['hidden_size'];ms=a.batch_sizes or ([1] if a.tp==1 else [1,2,4,8,16]);limit=a.max_per_wave or (a.tokens if a.tp==1 else 24)
    if a.tp==2 and c['model_type']!='qwen3':p.error('TP2 capture limited to original Qwen3 Dense')
    if min(ms)<1 or max(ms)>16 or min(limit,a.tokens,a.waves_per_shape)<1 or n%(64*a.tp):p.error('unsupported geometry')
    # No inherited experimental hook is allowed. The capture plugin exits before stock stock instrumentation patches.
    for k in list(os.environ):
        if k.startswith('HS') or k in ('LIGHTHEAD_PLUGIN_CONFIG','LIGHTHEAD_RUNTIME_CONFIG','LIGHTHEAD_TP_CONFIG','LIGHTHEAD_TRACE_FILE','LIGHTHEAD_CAPTURE_DIR') or k=='VLLM_BATCH_INVARIANT':os.environ.pop(k,None)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_PLUGINS='lighthead',LIGHTHEAD_CAPTURE_DIR=str(a.out),VLLM_USE_FLASHINFER_SAMPLER='0',LIGHTHEAD_FORCE_PYTORCH_SAMPLER='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',VLLM_MARLIN_USE_ATOMIC_ADD='0',VLLM_WORKER_MULTIPROC_METHOD='spawn')
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    tok=AutoTokenizer.from_pretrained(str(a.model),local_files_only=True);ps=prompts(a.prompts,CAPTURE_PROMPTS);ids=[tokenize(tok,t) for t in ps]
    max_len=max(1024,max(map(len,ids))+a.tokens+32)
    a.out.mkdir(parents=True,exist_ok=False);write(a.out/'config.json',dict(tp=a.tp,vocab=n,hidden=d,model=str(a.model)))
    manifest=dict(complete=False,kind='stock_hidden_rows' if a.tp==1 else 'tp2_stock_batches',capture_kind='stock_eager_decode',tp=a.tp,model=str(a.model),files=[],rows=0,counts_by_m={},settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()});write(a.out/'manifest.json',manifest);write(a.out/'prompts.json',dict(text=ps,token_ids=ids))
    kwargs=dict(model=str(a.model),dtype='half',tensor_parallel_size=a.tp,pipeline_parallel_size=1,linear_backend=a.linear_backend,enforce_eager=True,enable_prefix_caching=False,async_scheduling=False,generation_config='vllm',max_num_seqs=max(ms),max_num_batched_tokens=max(max_len,max(ms)*max(map(len,ids))),max_model_len=max_len,gpu_memory_utilization=a.gpu_memory_utilization,kv_cache_memory_bytes=a.kv_cache_memory_bytes)
    fields=getattr(EngineArgs,'__dataclass_fields__',{})
    if 'enable_flashinfer_autotune' in fields:kwargs['enable_flashinfer_autotune']=False
    elif 'disable_flashinfer_autotune' in fields:kwargs['disable_flashinfer_autotune']=True
    write(a.out/'engine_args.json',kwargs);llm=LLM(**kwargs)
    jobs=[(m,j) for m in ms for j in range(len(ps) if a.tp==1 else a.waves_per_shape)];rows=[]
    for wave,(m,j) in enumerate(jobs):
        reqs=[ids[(j*m+k)%len(ids)] for k in range(m)];params=[SamplingParams(n=1,temperature=a.temperature,top_k=a.sample_k,top_p=a.top_p,min_p=0.,repetition_penalty=1.,frequency_penalty=0.,presence_penalty=0.,seed=a.seed+wave*100+k,max_tokens=a.tokens,ignore_eos=True,skip_special_tokens=False) for k in range(m)]
        write(a.out/'armed.json',dict(wave=wave,shapes=ms,limit=limit))
        start=time.perf_counter()
        try:out=llm.generate([dict(prompt_token_ids=x) for x in reqs],params,use_tqdm=False)
        finally:(a.out/'armed.json').unlink(missing_ok=True)
        if len(out)!=m or any(len(o.outputs)!=1 or len(o.outputs[0].token_ids)!=a.tokens or list(o.prompt_token_ids)!=x for o,x in zip(out,reqs)):raise RuntimeError('capture output alignment failed')
        rows.append(dict(wave=wave,requested_m=m,seconds=time.perf_counter()-start,tokens=m*a.tokens,genre_indices=str([(j*m+k)%len(ids) for k in range(m)])))
        csvwrite(a.out/'capture_waves.csv',rows)
        print('[capture]',wave,m,flush=True)
    import torch
    rank0=sorted((a.out/'rank0').glob('wave*.pt'));counts=Counter()
    if not rank0:raise RuntimeError('capture hook not executed; install LightHead and inspect logs')
    if a.tp==2:
        rank1=sorted((a.out/'rank1').glob('wave*.pt'))
        if [x.name for x in rank0]!=[x.name for x in rank1]:raise RuntimeError('TP rank capture event mismatch')
    for f in rank0:
        z=torch.load(f,map_location='cpu',weights_only=True);m=z['m'];counts[m]+=1
        if a.tp==2:
            q=torch.load(a.out/'rank1'/f.name,map_location='cpu',weights_only=True)
            if q['m']!=m or not torch.equal(q['hidden'].view(torch.int16),z['hidden'].view(torch.int16)):raise RuntimeError('TP hidden mismatch')
            if 'stock' not in z:raise RuntimeError('actual gathered stock output missing; cannot certify TP2 reference')
            for r,t in enumerate((z,q)):
                if 'local' in t and not torch.equal(t['local'].contiguous().view(torch.int16),z['stock'][:,r*(n//2):(r+1)*(n//2)].contiguous().view(torch.int16)):raise RuntimeError('local vs gathered stock mismatch')
        manifest['files'].append(str(f.relative_to(a.out)));manifest['rows']+=m
    if not all(counts[m]>0 for m in ms):raise RuntimeError(f'missing actual M coverage {counts}; repeat capture')
    if a.tp==1:write(a.out/'head_meta.json',json.loads((a.out/'rank0'/'head_meta.json').read_text()))
    manifest.update(complete=True,counts_by_m=dict(counts));write(a.out/'manifest.json',manifest);print('capture complete',manifest['rows'],dict(counts),flush=True)
if __name__=='__main__':main()
