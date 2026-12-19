#!/usr/bin/env python3
"""Capture a fixed bank of real vLLM decode states for untimed refinement analysis."""
import argparse
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--model',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--tp',type=int,choices=[1,2],default=1)
    p.add_argument('--rows',type=int,default=512)
    p.add_argument('--concurrency',type=int,default=8)
    p.add_argument('--input-len',type=int,default=128);p.add_argument('--output-len',type=int,default=128)
    p.add_argument('--max-model-len',type=int,default=1024)
    p.add_argument('--seed',type=int,default=1270000)
    p.add_argument('--sample-k',type=int,default=20);p.add_argument('--top-p',type=float,default=.95)
    p.add_argument('--temperature',type=float,default=.6)
    p.add_argument('--linear-backend',choices=['marlin','humming'],default='marlin')
    p.add_argument('--gpu-memory-utilization',type=float,default=.6)
    p.add_argument('--kv-cache-memory-bytes',type=int,default=4294967296)
    p.add_argument('--prompts',type=Path)
    p.add_argument('--random-input',action='store_true')
    a=p.parse_args()
    if not 1<=a.rows<=a.concurrency*(a.output_len-1):p.error('increase concurrency/output-len to collect enough decode rows')
    if a.max_model_len<a.input_len+a.output_len:p.error('max-model-len too small')
    if a.out.exists():p.error('output directory already exists')
    # Stock engine, no accidental activation of an installed analysis plugin.
    for k in list(os.environ):
        if k.startswith(('LIGHTHEAD_','HS')) and k not in ('LIGHTHEAD_HF_LOCAL_ONLY','LIGHTHEAD_HF_REFRESH'):
            os.environ.pop(k,None)
    os.environ.pop('USE_LIGHTHEAD',None)
    os.environ.pop('VLLM_BATCH_INVARIANT',None);os.environ.pop('VLLM_USE_V2_MODEL_RUNNER',None)
    os.environ.update(VLLM_PLUGINS='',VLLM_USE_FLASHINFER_SAMPLER='0',
        CUBLAS_WORKSPACE_CONFIG=':4096:8',VLLM_MARLIN_USE_ATOMIC_ADD='0',
        VLLM_WORKER_MULTIPROC_METHOD='spawn')
    import torch
    from vllm import LLM,SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    from lighthead.integration.vllm.contract import resolve_evaluation_model
    from lighthead.integration.vllm.offline import engine_args
    from lighthead.integration.vllm.workload import bank_tokens
    from lighthead.research.hidden_capture import EXTENSION_CLASS
    if torch.cuda.device_count()!=a.tp:raise RuntimeError(f'expose exactly {a.tp} CUDA devices')
    a.model,config=resolve_evaluation_model(a.model)
    a.model=str(a.model);a.dtype='half'
    a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=False)
    kw=engine_args(vars(a),a.tp);fields=EngineArgs.__dataclass_fields__
    if not {'worker_extension_cls','enable_batch_sharded_sampling'}<=fields.keys():
        raise RuntimeError('unsupported vLLM EngineArgs')
    kw.update(worker_extension_cls=EXTENSION_CLASS,enable_batch_sharded_sampling=False)
    if 'enable_flashinfer_autotune' in fields:kw['enable_flashinfer_autotune']=False
    elif 'disable_flashinfer_autotune' in fields:kw['disable_flashinfer_autotune']=True
    prompts=bank_tokens(a,config,a.concurrency)
    (a.out/'workload.json').write_text(json.dumps(dict(model=a.model,settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},prompts=prompts),indent=2))
    llm=LLM(**kw)
    opened=llm.collective_rpc('lighthead_capture_start',timeout=120,args=(a.rows,))
    if sorted(r['rank'] for r in opened)!=list(range(a.tp)):raise RuntimeError('capture start rank mismatch')
    params=[SamplingParams(n=1,temperature=a.temperature,top_k=a.sample_k,top_p=a.top_p,
        min_p=0.,seed=a.seed+j,max_tokens=a.output_len,ignore_eos=True) for j in range(a.concurrency)]
    llm.generate([dict(prompt_token_ids=x) for x in prompts],params,use_tqdm=False)
    records=llm.collective_rpc('lighthead_capture_finish',timeout=120,args=(str(a.out),))
    if sorted(r['rank'] for r in records)!=list(range(a.tp)) or any(r['rows']!=a.rows for r in records):
        raise RuntimeError('capture completion mismatch')
    identical=len({r['sha256'] for r in records})==1
    (a.out/'manifest.json').write_text(json.dumps(dict(complete=True,model=a.model,tp=a.tp,rank_states_identical=identical,ranks=records),indent=2))
    print(f'Captured {a.rows} ordinary decode rows per rank; identical rank states={identical}. Files: {a.out}',flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
