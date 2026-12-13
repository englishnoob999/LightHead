"""One fresh vLLM process per diagnostic run; reuses original HTTP harness."""
import concurrent.futures,json,os,sys,time,fcntl
from pathlib import Path
from types import SimpleNamespace
from lighthead.utils.common import write

def snapshot(p):return json.loads(p.read_text())

def run_http(a,root,folder,bank):
    from lighthead.integration.graph_runtime.server import server
    from lighthead.benchmarks.http.run import request
    max_len=max(1024,a.input_len+max(a.output_len,a.warmup_output_len)+32)
    def wave(url,rows,length):
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
            fs=[ex.submit(request,url,r['prompt'],r['seed'],a,length) for r in rows]
            return [f.result()['token_ids'] for f in fs]
    with server(a,folder/'server',mode='stock',max_len=max_len,concurrency=a.concurrency,execution='graph') as (url,log):
        check_loaded(snapshot(log),a.mode)
        wave(url,bank[:a.concurrency],a.warmup_output_len);before=snapshot(log)
        ids=[]
        for i in range(1,a.waves+1):
            ids.extend(wave(url,bank[i*a.concurrency:(i+1)*a.concurrency],a.output_len));write(folder/'partial_tokens.json',ids);print('wave',i,flush=True)
        after=snapshot(log)
    return ids,before,after

def check_loaded(z,mode):
    m=z['loaded'].get('lighthead_runtime',{})
    if m.get('mode')!=mode or not m.get('ready'):raise RuntimeError('LightHead runtime hook missing; install LightHead with pip install -e . --no-deps')
    if mode=='speed' and (m.get('profiler_qualification') is not False or not m.get('cache_hit_ms')):raise RuntimeError('qualification profiler forbidden in speed')

def run_fixed(a,folder,bank):
    # Offline submission: one generate() call per entire wave, same length and unique RNG seed.
    # Not a claim of fixed scheduling until the actual trace confirms all decode rows.
    audit=folder/'runtime_diagnostics.json';os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_PLUGINS='lighthead',LIGHTHEAD_BASE_MODE='stock',LIGHTHEAD_DIAGNOSTICS_FILE=str(audit),LIGHTHEAD_BASE_TOPK='0',LIGHTHEAD_BASE_GROUP=str(a.head_group),LIGHTHEAD_EXECUTION='graph',LIGHTHEAD_QUALITY_STEPS='0',MAX_JOBS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CTA_MARLIN='0',CTA_GRAIN_SIM='0',CTA_PV='0',MARLIN18_ENABLE='0')
    os.environ.pop('VLLM_USE_V2_MODEL_RUNNER',None);os.environ.pop('VLLM_HUMMING_INPUT_QUANT_CONFIG',None)
    from vllm import LLM,SamplingParams
    max_len=max(1024,a.input_len+max(a.output_len,a.warmup_output_len)+32)
    kwargs=dict(model=str(a.model),dtype='half',tensor_parallel_size=1,pipeline_parallel_size=1,linear_backend=a.linear_backend,enable_prefix_caching=False,async_scheduling=False,generation_config='vllm',max_num_seqs=a.concurrency,max_num_batched_tokens=max(max_len,a.concurrency*a.input_len),max_model_len=max_len,gpu_memory_utilization=a.gpu_memory_utilization,kv_cache_memory_bytes=a.kv_cache_memory_bytes,compilation_config=dict(mode=0,cudagraph_mode='FULL_DECODE_ONLY',decode_cudagraph_capture_request_sizes=list(range(1,min(a.concurrency,8)+1))+([a.concurrency] if a.concurrency>8 else [])))
    # Use version's EngineArgs field if exposed, do not guess the spelling.
    from vllm.engine.arg_utils import EngineArgs
    fields=getattr(EngineArgs,'__dataclass_fields__',{})
    if 'enable_flashinfer_autotune' in fields:kwargs['enable_flashinfer_autotune']=False
    elif 'disable_flashinfer_autotune' in fields:kwargs['disable_flashinfer_autotune']=True
    write(folder/'offline_args.json',kwargs)
    with open('/tmp/lighthead_benchmark.lock','a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        llm=LLM(**kwargs)
        def wave(rows,length):
            params=[SamplingParams(n=1,temperature=a.temperature,top_p=a.top_p,top_k=a.sample_k,min_p=0.,repetition_penalty=1.,frequency_penalty=0.,presence_penalty=0.,seed=r['seed'],max_tokens=length,ignore_eos=True,skip_special_tokens=False) for r in rows]
            result=llm.generate([dict(prompt_token_ids=r['prompt']) for r in rows],params,use_tqdm=False)
            if len(result)!=len(rows):raise RuntimeError('offline output count mismatch')
            ids=[]
            for r,o in zip(rows,result):
                if list(o.prompt_token_ids)!=r['prompt'] or len(o.outputs)!=1 or len(o.outputs[0].token_ids)!=length:raise RuntimeError('offline output order/prompt/length mismatch')
                ids.append(list(o.outputs[0].token_ids))
            return ids
        check_loaded(snapshot(audit),a.mode)
        wave(bank[:a.concurrency],a.warmup_output_len);before=snapshot(audit);ids=[]
        for i in range(1,a.waves+1):
            ids.extend(wave(bank[i*a.concurrency:(i+1)*a.concurrency],a.output_len));write(folder/'partial_tokens.json',ids);print('fixed wave',i,flush=True)
        after=snapshot(audit)
    return ids,before,after

def main():
    root=Path(sys.argv[1]);name=sys.argv[2];folder=root/name;m=snapshot(root/'manifest.json');a=SimpleNamespace(**m['args']);a.model=Path(a.model);a.asset=Path(a.asset);a.nsys=False;a.mode=snapshot(folder/'config.json')['mode'];bank=m['warmup']+m['requests']
    ids,before,after=(run_http(a,root,folder,bank) if m['schedule']=='http' else run_fixed(a,folder,bank));write(folder/'tokens.json',ids);write(folder/'before.json',before);write(folder/'after.json',after)
    def delta(k):return after['counts'].get(k,0)-before['counts'].get(k,0)
    ms={str(z):dict(attempted=delta(f'lighthead_runtime_m{z}_attempted'),audited=delta(f'lighthead_runtime_m{z}_audited'),routes=[delta(f'lighthead_runtime_m{z}_route{i}') for i in range(5)]) for z in m['settings']['batch_sizes']}
    meta=after['loaded']['lighthead_runtime'];write(folder/'diagnostics.json',dict(per_shape=ms,audit_bad=delta('lighthead_runtime_bad'),attempted_batches=sum(z['attempted'] for z in ms.values()),profiler_qualification=meta.get('profiler_qualification'),loaded=meta,note='Speed counters may lag; trace sync changes scheduling; not a performance benchmark'))
if __name__=='__main__':main()
