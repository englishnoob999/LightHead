"""stock capture server launch contract with diagnostic-only backend override."""
import os,subprocess,fcntl,socket,contextlib,json,signal,sys,time
from pathlib import Path
from lighthead.integration.bootstrap.run import wait,stop
from lighthead.data.checkpoint_tools.common import write_json

@contextlib.contextmanager
def server(a,folder,mode='stock',topk=0,capture=None,max_len=1024,concurrency=1,execution='eager'):
    folder=Path(folder).resolve();folder.mkdir(parents=True,exist_ok=False)
    audit=folder/'runtime_diagnostics.json';env=os.environ.copy()
    for k in list(env):
        if k.startswith(('HS04','stock capture')) or k in ('VLLM_USE_V2_MODEL_RUNNER','VLLM_HUMMING_INPUT_QUANT_CONFIG'):env.pop(k,None)
    env.update(PYTHONPATH=str(Path(__file__).resolve().parents[3])+os.pathsep+env.get('PYTHONPATH',''),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_PLUGINS='lighthead',LIGHTHEAD_BASE_MODE=mode,LIGHTHEAD_DIAGNOSTICS_FILE=str(audit),LIGHTHEAD_BASE_TOPK=str(topk),LIGHTHEAD_BASE_GROUP=str(a.head_group),LIGHTHEAD_EXECUTION=execution,LIGHTHEAD_QUALITY_STEPS='0',MAX_JOBS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CTA_MARLIN='0',CTA_GRAIN_SIM='0',CTA_PV='0',MARLIN18_ENABLE='0')
    if capture is not None:env['LIGHTHEAD_STOCK_CAPTURE_DIR']=str(Path(capture).resolve())
    cmd=['vllm','serve',str(Path(a.model).resolve()),'--served-model-name','lighthead-model','--host','127.0.0.1','--port',str(a.port),'--dtype','half','--tensor-parallel-size','1','--pipeline-parallel-size','1','--linear-backend',a.linear_backend,'--no-enable-prefix-caching','--no-async-scheduling','--disable-flashinfer-autotune','--generation-config','vllm','--max-num-seqs',str(concurrency),'--max-num-batched-tokens',str(max(max_len,1024,concurrency)),'--max-model-len',str(max_len),'--gpu-memory-utilization',str(a.gpu_memory_utilization)]
    cfg=json.loads((Path(a.model)/'config.json').read_text())
    if cfg.get('model_type')=='qwen3_5':cmd+=['--language-model-only']
    if getattr(a,'kv_cache_memory_bytes',None) is not None:cmd+=['--kv-cache-memory-bytes',str(a.kv_cache_memory_bytes)]
    if execution=='eager':cmd+=['--enforce-eager']
    else:cmd+=['--compilation-config',json.dumps(dict(mode=0,cudagraph_mode='FULL_DECODE_ONLY',decode_cudagraph_capture_request_sizes=list(range(1,min(concurrency,8)+1))+([concurrency] if concurrency>8 else [])))]
    pidfile=folder/'api.pid'
    if a.nsys:
        cmd=[a.nsys_bin,'profile','--trace=cuda,nvtx','--cuda-graph-trace='+a.nsys_graph_trace,
             '--sample=none','--cpuctxsw=none','--trace-fork-before-exec=true',
             '--capture-range=cudaProfilerApi','--capture-range-end=stop','--flush-on-cudaprofilerstop=true',
             '--force-overwrite=true','-o',str(folder.parent/'timeline'),
             sys.executable,'-m','lighthead.integration.graph_runtime.exec_server',str(pidfile)]+cmd
    write_json(folder/'command.json',dict(cmd=cmd,settings={k:v for k,v in env.items() if k.startswith(('LIGHTHEAD_','HS04','HS053','HS063','HS065','HS068','HS069','VLLM_USE_FLASHINFER_SAMPLER','VLLM_BATCH_INVARIANT','HS071','HS072','HS073','HS074','HS075'))}))
    with open('/tmp/lighthead_benchmark.lock','a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with socket.socket() as s:
            if s.connect_ex(('127.0.0.1',a.port))==0:raise RuntimeError('port occupied')
        with (folder/'server.log').open('w') as log:
            p=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                url=f'http://127.0.0.1:{a.port}';initial=wait(p,url,audit,a.startup_timeout)
                if mode!='stock' and initial['loaded'].get('head',{}).get('topk')!=topk:raise RuntimeError('head preflight mismatch')
                yield url,audit
            finally:
                if not a.nsys:stop(p)
                else:stop_nsys(p,pidfile)

def stop_nsys(p,pidfile):
    # Terminate the API server, not the Nsight collector or the worker group.
    # API shutdown normally reaps EngineCore, while nsys writes its report.
    try:
        pid,start=pidfile.read_text().split();pid=int(pid)
        if Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]==start:
            os.kill(pid,signal.SIGTERM)
    except (OSError,ValueError):pass
    try:p.wait(timeout=120)
    except subprocess.TimeoutExpired:
        print('[conditional fallback] Nsight shutdown timed out; requesting collector interrupt',flush=True)
        p.send_signal(signal.SIGINT)
        try:p.wait(timeout=60)
        except subprocess.TimeoutExpired:stop(p)
    if p.returncode not in (0,None):print('[conditional fallback] Nsight exit status',p.returncode,flush=True)


