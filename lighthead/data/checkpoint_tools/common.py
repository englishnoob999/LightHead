import os,sys,json,subprocess,fcntl,socket,contextlib,urllib.request
from pathlib import Path
from lighthead.integration.bootstrap.run import wait,stop


def write_json(p,x):
    p=Path(p);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False));tmp.replace(p)


def post(url,payload,timeout=600):
    req=urllib.request.Request(url+'/v1/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(req,timeout=timeout) as r:return json.load(r)
    except urllib.error.HTTPError as e:raise RuntimeError(f'HTTP {e.code}: {e.read().decode(errors="replace")}') from e


@contextlib.contextmanager
def server(a,folder,mode='stock',topk=0,capture=None,max_len=1024,concurrency=1,execution='eager'):
    folder=Path(folder).resolve();folder.mkdir(parents=True,exist_ok=False)
    audit=folder/'runtime_diagnostics.json';env=os.environ.copy()
    for k in list(env):
        if k.startswith(('HS04','stock capture')) or k in ('VLLM_USE_V2_MODEL_RUNNER','VLLM_HUMMING_INPUT_QUANT_CONFIG'):env.pop(k,None)
    env.update(PYTHONPATH=str(Path(__file__).resolve().parents[3])+os.pathsep+env.get('PYTHONPATH',''),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_PLUGINS='lighthead',LIGHTHEAD_BASE_MODE=mode,LIGHTHEAD_DIAGNOSTICS_FILE=str(audit),LIGHTHEAD_BASE_TOPK=str(topk),LIGHTHEAD_BASE_GROUP=str(a.head_group),LIGHTHEAD_EXECUTION=execution,LIGHTHEAD_QUALITY_STEPS='0',MAX_JOBS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CTA_MARLIN='0',CTA_GRAIN_SIM='0',CTA_PV='0',MARLIN18_ENABLE='0')
    if capture is not None:env['LIGHTHEAD_STOCK_CAPTURE_DIR']=str(Path(capture).resolve())
    cmd=['vllm','serve',str(Path(a.model).resolve()),'--served-model-name','lighthead-model','--host','127.0.0.1','--port',str(a.port),'--dtype','half','--tensor-parallel-size','1','--pipeline-parallel-size','1','--linear-backend','humming','--no-enable-prefix-caching','--no-async-scheduling','--disable-flashinfer-autotune','--generation-config','vllm','--max-num-seqs',str(concurrency),'--max-num-batched-tokens',str(max(max_len,1024,concurrency)),'--max-model-len',str(max_len),'--gpu-memory-utilization',str(a.gpu_memory_utilization)]
    if getattr(a,'kv_cache_memory_bytes',None) is not None:cmd+=['--kv-cache-memory-bytes',str(a.kv_cache_memory_bytes)]
    if execution=='eager':cmd+=['--enforce-eager']
    else:cmd+=['--compilation-config',json.dumps(dict(mode=0,cudagraph_mode='FULL_DECODE_ONLY',decode_cudagraph_capture_request_sizes=list(range(1,min(concurrency,8)+1))+([concurrency] if concurrency>8 else [])))]
    write_json(folder/'command.json',dict(cmd=cmd,settings={k:v for k,v in env.items() if k.startswith(('LIGHTHEAD_','HS04','HS053','HS063','HS065','HS068','HS069','VLLM_USE_FLASHINFER_SAMPLER'))}))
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
            finally:stop(p)


def args_common(p):
    p.add_argument('--model',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--port',type=int,default=8000);p.add_argument('--startup-timeout',type=int,default=600)
    p.add_argument('--request-timeout',type=int,default=600);p.add_argument('--gpu-memory-utilization',type=float,default=.65)
    p.add_argument('--head-group',type=int,choices=[32,64,128],default=128)


def ks(s):
    a=list(map(int,s.split(',')))
    if not a or min(a)<0 or len(set(a))!=len(a):raise ValueError('unique nonnegative Top-K values required')
    return a
