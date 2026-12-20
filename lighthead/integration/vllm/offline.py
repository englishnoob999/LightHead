"""TP1 offline driver; same prompts, seed, wave lengths and engine settings as TP2.
All diagnostics cross named RPC outside timed generation. No callable serialization.
"""
import contextlib,json,os,subprocess,sys,time
from pathlib import Path
from lighthead.utils.common import write,gpu_snapshot

EXTENSION_CLASS='lighthead.integration.vllm.offline.LightHeadTP1WorkerExtension'
class LightHeadTP1WorkerExtension:
    def lighthead_tp1_flush_diagnostics(self,reset=False):
        from .live import flush_worker
        return flush_worker(bool(reset))

def lengths(count,length,staggered):
    return [max(1,(j+1)*length//count) if staggered else length for j in range(count)]

def engine_args(a,tp=1):
    c=a['concurrency'];max_len=a.get('max_model_len') or max(1024,a['input_len']+max(a['output_len'],a.get('warmup_output_len',a.get('warmup',64)))+32)
    kw=dict(model=a['model'],dtype=a.get('dtype','half'),tensor_parallel_size=tp,pipeline_parallel_size=1,linear_backend=a['linear_backend'],enable_prefix_caching=False,async_scheduling=False,generation_config='vllm',max_num_seqs=c,max_num_batched_tokens=max(1024,c*a['input_len']),max_model_len=max_len,gpu_memory_utilization=a['gpu_memory_utilization'],kv_cache_memory_bytes=a['kv_cache_memory_bytes'],compilation_config=dict(mode=0,cudagraph_mode='FULL_DECODE_ONLY',decode_cudagraph_capture_request_sizes=sorted(set(list(range(1,min(c,8)+1))+[c]))))
    # Offline workloads contain only token IDs, never media or precomputed
    # multimodal embeddings. Gemma4 forces unchunked MM input, so its
    # unused encoder budget can exceed the text batch budget (e.g. C=1).
    # Keep the same text scheduling budget for stock, speed, Qrita and
    # same-state evaluation; disable the unused modalities for Gemma4.
    config_path=Path(a['model'])/'config.json'
    if config_path.is_file():
        config=json.loads(config_path.read_text(encoding='utf-8'))
        if config.get('model_type')=='gemma4' or any(isinstance(config.get(k),dict) for k in ('vision_config','audio_config','video_config')):
            kw['language_model_only']=True
    if a.get('trust_remote_code',False):kw['trust_remote_code']=True
    return kw

def worker(config):
    cfg=json.loads(Path(config).read_text());a=cfg['offline_bench'];root=Path(cfg['root']);log=root/'runtime_diagnostics.json'
    os.environ.update(LIGHTHEAD_RUNTIME_CONFIG=str(Path(config).resolve()),LIGHTHEAD_BASE_MODE='stock',LIGHTHEAD_DIAGNOSTICS_FILE=str(log),LIGHTHEAD_EXPLICIT_DIAGNOSTICS='1',VLLM_PLUGINS='lighthead',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_USE_FLASHINFER_SAMPLER='0',LIGHTHEAD_FORCE_PYTORCH_SAMPLER='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',VLLM_MARLIN_USE_ATOMIC_ADD='0',VLLM_WORKER_MULTIPROC_METHOD='spawn')
    for key in ('VLLM_BATCH_INVARIANT','VLLM_USE_V2_MODEL_RUNNER','VLLM_HUMMING_INPUT_QUANT_CONFIG','LIGHTHEAD_TP_CONFIG','LIGHTHEAD_CAPTURE_DIR','LIGHTHEAD_TRACE_FILE'):os.environ.pop(key,None)
    from vllm import LLM,SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    import torch
    if torch.cuda.device_count()!=1:raise RuntimeError('TP1 offline requires exactly one visible CUDA GPU')
    kw=engine_args(a);fields=EngineArgs.__dataclass_fields__
    if 'language_model_only' not in fields:kw.pop('language_model_only',None)
    for k in ('worker_extension_cls','enable_batch_sharded_sampling'):
        if k not in fields:raise RuntimeError('unsupported vLLM EngineArgs: '+k)
    kw.update(worker_extension_cls=EXTENSION_CLASS,enable_batch_sharded_sampling=False)
    if 'enable_flashinfer_autotune' in fields:kw['enable_flashinfer_autotune']=False
    elif 'disable_flashinfer_autotune' in fields:kw['disable_flashinfer_autotune']=True
    write(root/'engine_args.json',kw);llm=LLM(**kw)
    def flush(reset=False):
        r=llm.collective_rpc('lighthead_tp1_flush_diagnostics',timeout=120,args=(reset,))
        if len(r)!=1 or r[0].get('mode')!=cfg['mode']:raise RuntimeError(f'invalid TP1 diagnostics reply: {r}')
        return json.loads(log.read_text())
    write(root/'startup.json',flush());bank=json.loads(Path(a['workload']).read_text())['prompts']
    for i in range(a['waves']+1):
        count=a['concurrency'];ls=lengths(count,a['warmup_output_len'] if i==0 else a['output_len'],a['staggered']);start=i*count;ps=bank[start:start+count]
        params=[SamplingParams(n=1,temperature=a['temperature'],top_k=a['sample_k'],top_p=a['top_p'],min_p=0.,repetition_penalty=1.,frequency_penalty=0.,presence_penalty=0.,seed=a['seed']+start+j,max_tokens=ls[j],ignore_eos=True,skip_special_tokens=False) for j in range(count)]
        t=time.perf_counter();out=llm.generate([dict(prompt_token_ids=x) for x in ps],params,use_tqdm=False);elapsed=time.perf_counter()-t
        if len(out)!=count or any(len(o.outputs)!=1 or len(o.outputs[0].token_ids)!=n or list(o.prompt_token_ids)!=p for o,p,n in zip(out,ps,ls)):raise RuntimeError('request alignment/length mismatch')
        diag=flush(reset=i==0)
        if i==0:write(root/'gpu_before.json',gpu_snapshot())
        if i==a['waves']:write(root/'gpu_after.json',gpu_snapshot())
        write(root/f'wave{i}.json',dict(seconds=elapsed,requests=[dict(tokens=n,token_ids=list(o.outputs[0].token_ids)) for o,n in zip(out,ls)],diagnostics=diag));print('[TP1 offline]',cfg['mode'],i,sum(ls)/elapsed,flush=True)

@contextlib.contextmanager
def session(a,folder,config):
    root=Path(folder);cfg=json.loads(config.read_text())
    # Workload-only data deliberately not included in Native identity; see identity_config.
    cfg['offline_bench']={k:(str(v) if isinstance(v,Path) else v) for k,v in vars(a).items() if k in ('model','concurrency','input_len','output_len','max_model_len','warmup_output_len','waves','seed','sample_k','top_p','temperature','linear_backend','gpu_memory_utilization','kv_cache_memory_bytes','staggered','trust_remote_code')};cfg['offline_bench']['workload']=str(a.out/'workload.json');write(config,cfg)
    with (root/'worker.log').open('w') as log:
        subprocess.run([sys.executable,'-u','-m',__name__,'--worker',str(config)],stdout=log,stderr=subprocess.STDOUT,check=True)
    path=root/'replay_diagnostics.json';write(path,json.loads((root/'startup.json').read_text()));yield root,path

def read_wave(root,path,i):
    d=json.loads((root/f'wave{i}.json').read_text());write(path,d['diagnostics']);return d['requests'],d['seconds']

if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1]!='--worker':raise SystemExit('internal worker only')
    worker(sys.argv[2])
