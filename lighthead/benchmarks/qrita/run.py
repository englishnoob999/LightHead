"""Replay completed conditional dispatch/model-family support TP1 HTTP measurements with Qrita and qualified speed.
No previous source files or plans are modified by this driver.
Existing speed cache is used through its original validation and revocation logic.
"""
import argparse, concurrent.futures, contextlib, csv, fcntl, json, math, os, random, socket, statistics, struct, subprocess, time, urllib.request
from pathlib import Path
from types import SimpleNamespace

MODES=('legacy','qrita','proposed')
MS=(1,2,4,8,16)

def read(p): return json.loads(Path(p).read_text())
def write(p,x):
    p=Path(p); t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n');t.replace(p)
def csvrows(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def savecsv(p,rs):
    if not rs:return
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
def require(x,why):
    if not x:raise RuntimeError(why)
def f32(x):return struct.unpack('f',struct.pack('f',float(x)))[0]
def arg(cmd,name):
    require(cmd.count(name)==1,'missing/duplicate server option '+name)
    return cmd[cmd.index(name)+1]
def clean_env(base):
    e={k:v for k,v in base.items() if not k.startswith(('HS','LIGHTHEAD_','CTA_')) and k not in ('MARLIN18_ENABLE','VLLM_PLUGINS','VLLM_USE_V2_MODEL_RUNNER','VLLM_HUMMING_INPUT_QUANT_CONFIG','VLLM_BATCH_INVARIANT','VLLM_USE_FLASHINFER_SAMPLER')}
    e.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',VLLM_MARLIN_USE_ATOMIC_ADD='0',VLLM_USE_FLASHINFER_SAMPLER='0',MAX_JOBS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CTA_MARLIN='0',CTA_GRAIN_SIM='0',CTA_PV='0',MARLIN18_ENABLE='0')
    return e

def load_case(src,c,a):
    src=src.resolve(); mf=read(src/'manifest.json'); require(mf.get('complete') is True,'incomplete original run: '+str(src))
    rows={r['mode']:r for r in csvrows(src/'comparison.csv')};require(all(k in rows for k in ('stock','audit','speed')),'original stock/audit/speed required')
    require(int(rows['audit']['audit_bad'])==0 and int(rows['audit']['attempted_tokens'])>0,'original audit not clean')
    require(int(rows['speed']['fast_tokens_observed'])>0 and rows['speed']['profiler_qualification']=='False','original speed not qualified')
    require(all(int(rows[k]['concurrency'])==c for k in ('stock','audit','speed')),'source concurrency mismatch')
    stock_cmd=read(src/'stock/server/command.json')['cmd'];speed_cmd=read(src/'speed/server/command.json')['cmd']
    require(stock_cmd==speed_cmd,'original stock/speed CLI differs')
    cmd=list(stock_cmd);require(cmd[:2]==['vllm','serve'] and arg(cmd,'--tensor-parallel-size')=='1' and arg(cmd,'--pipeline-parallel-size')=='1','requires recorded TP1 serve command')
    require(arg(cmd,'--max-num-seqs')==str(c) and arg(cmd,'--served-model-name')=='lighthead-model' and '--compilation-config' in cmd,'unexpected server graph settings')
    require('--enforce-eager' not in cmd,'expected graph run')
    require(Path(cmd[2]).resolve()==a.model.resolve(),'source model mismatch')
    configs={mode:read(src/f'{old}/config.json') for mode,old in [('legacy','stock'),('proposed','speed')]}
    for mode,old in [('legacy','stock'),('proposed','speed')]:
        cfg=configs[mode];require(cfg['mode']==old and cfg['batch_sizes']==[c],'source config shape/mode mismatch')
        require(cfg['sampler']==mf['settings']['sampler'],'sampler mismatch')
        require(cfg.get('conditional_dispatch') is True,'requires conditional dispatch/model-family support path')
    require({k:v for k,v in configs['legacy'].items() if k not in ('mode','root')}=={k:v for k,v in configs['proposed'].items() if k not in ('mode','root')},'source stock and speed configs differ')
    sam=configs['proposed']['sampler'];require(0<int(sam['k']) and 0<float(sam['p'])<1 and float(sam['temperature'])>0,'requires active top-k and top-p')
    reqs=read(src/'stock/tokens.json');require(reqs and len(reqs)%c==0,'invalid stock requests')
    outlen=len(reqs[0]);waves=len(reqs)//c;require(all(len(x)==outlen for x in reqs),'varying output length')
    require(int(rows['stock']['total_tokens'])==int(rows['speed']['total_tokens'])==waves*c*outlen,'original token counts differ')
    w=src/'workload.json'
    if w.is_file():
        w=read(w);bank=w['prompts'];seed=int(w['seed']);origin='recorded model-family support token bank'
    else:
        require(a.legacy_random_seed is not None,'conditional dispatch has no workload.json; provide --legacy-random-seed and original --legacy-input-len')
        seed=a.legacy_random_seed;vocab=read(a.model/'config.json')['vocab_size'];rng=random.Random(seed)
        bank=[[rng.randrange(100,min(vocab,10000)) for _ in range(a.legacy_input_len)] for _ in range((waves+1)*c)];origin='reconstructed conditional dispatch random bank (user-supplied original seed/input length)'
    require(len(bank)==(waves+1)*c and all(isinstance(x,list) and x and all(type(y)==int for y in x) for x in bank),'invalid prompt bank')
    require(max(map(len,bank))+max(outlen,a.warmup_output_len)<=int(arg(cmd,'--max-model-len')),'workload exceeds original max-model-len')
    return dict(src=src,cmd=cmd,configs=configs,rows=rows,seed=seed,bank=bank,origin=origin,waves=waves,outlen=outlen,c=c,sampler=sam)

def plugin_dist(root):
    # Private, local metadata; no pip install or changes to the existing plugin.
    d=root/'lighthead_qrita_precision-0.1.dist-info';d.mkdir(parents=True)
    (d/'METADATA').write_text('Metadata-Version: 2.1\nName: lighthead-qrita-precision\nVersion: 0.1\n')
    (d/'entry_points.txt').write_text('[vllm.general_plugins]\nlighthead_qrita_precision = lighthead.benchmarks.qrita.precision:register\n')

def launch_spec(case,mode,folder,port):
    cmd=list(case['cmd']);cmd[cmd.index('--port')+1]=str(port)
    env=clean_env(os.environ);workspace=Path(__file__).resolve().parents[3]
    env['PYTHONPATH']=str(workspace)+os.pathsep+env.get('PYTHONPATH','')
    audit=folder/'runtime_diagnostics.json'
    if mode=='qrita':
        plug=folder/'plugins';plugin_dist(plug)
        env.update(VLLM_PLUGINS='lighthead_qrita_precision',LIGHTHEAD_QRITA_WITNESS_DIR=str(folder),PYTHONPATH=str(plug)+os.pathsep+env['PYTHONPATH'])
    else:
        cfg=dict(case['configs'][mode]);cfg.update(root=str(folder),refresh_qualification=False)
        # Keep original audit_file/cache_dir; runtime validates the current fingerprint.
        require(Path(cfg['cache_dir']).is_dir(),'original cache unavailable: '+cfg['cache_dir'])
        write(folder/'config.json',cfg)
        env.update(VLLM_PLUGINS='lighthead',LIGHTHEAD_BASE_MODE='stock',LIGHTHEAD_DIAGNOSTICS_FILE=str(audit),LIGHTHEAD_BASE_TOPK='0',LIGHTHEAD_BASE_GROUP='128',LIGHTHEAD_EXECUTION='graph',LIGHTHEAD_QUALITY_STEPS='0',LIGHTHEAD_RUNTIME_CONFIG=str(folder/'config.json'),LIGHTHEAD_FORCE_PYTORCH_SAMPLER='1')
    return cmd,env,audit

@contextlib.contextmanager
def server(case,mode,folder,a):
    from lighthead.integration.bootstrap.run import stop,wait
    folder.mkdir(parents=True,exist_ok=False);cmd,env,audit=launch_spec(case,mode,folder,a.port)
    write(folder/'command.json',dict(cmd=cmd,env={k:v for k,v in env.items() if k.startswith(('HS','LIGHTHEAD_','VLLM_','CUBLAS_','CUDA_VISIBLE_DEVICES','NVIDIA_TF32','OMP_','MKL_'))}))
    url=f'http://127.0.0.1:{a.port}'
    with open('/tmp/lighthead_benchmark.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with socket.socket() as s:require(s.connect_ex(('127.0.0.1',a.port))!=0,'port occupied')
        with (folder/'server.log').open('w') as log:
            proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                if mode=='qrita':
                    end=time.monotonic()+a.startup_timeout
                    while time.monotonic()<end:
                        require(proc.poll() is None,'Qrita server exited; inspect '+str(folder/'server.log'))
                        try:
                            with urllib.request.urlopen(url+'/health',timeout=2) as r:
                                if r.status==200:break
                        except OSError:pass
                        time.sleep(2)
                    else:raise TimeoutError('Qrita readiness timeout')
                    require(list(folder.glob('precision.*.json')),'precision plugin did not load')
                    (folder/'armed').touch()
                else:
                    d=wait(proc,url,audit,a.startup_timeout);meta=d['loaded'].get('lighthead_runtime',{})
                    require(meta.get('ready') and meta.get('mode')==case['configs'][mode]['mode'] and meta.get('conditional_dispatch') is True and bool(meta.get('multimodel_support',False))==bool(case['configs'][mode].get('multimodel_support',False)),'old hook not ready')
                    if mode=='proposed':
                        require(meta.get('profiler_qualification') is False and case['c'] in meta.get('cache_hit_ms',[]) and case['c'] in meta.get('paths',[]),'speed cache missing or invalid')
                        old=read(case['src']/'speed/diagnostics.json')['loaded']
                        require(meta.get('fingerprint')==old.get('fingerprint'),'speed fingerprint differs from original')
                yield url,audit
            finally:stop(proc)

def witness(folder,vocab):
    found=[read(p) for p in folder.glob('qrita.*.json')]
    require(len(found)==1,'expected one worker Qrita warmup dispatch; inspect server.log (no timed result labeled Qrita)')
    z=found[0];require(z['restored'] and z['shape'][-1]==vocab and z['top_k_present'] and z['top_p_present'] and z['dtype']=='torch.float32','unexpected Qrita dispatch')
    prec=read(folder/f"precision.{z['pid']}.json")
    require(not prec['tf32'] and not prec['fp16_reduced'] and prec['fp16_accum'] in (None,False),'precision flags differ')
    return dict(dispatch=z,precision=prec,note='actual GPU dispatch during untimed request; function restored before timing; not a timed GPU trace')

def bench(case,mode,folder,a):
    from lighthead.benchmarks.http.run import request
    from lighthead.utils.common import gpu_snapshot,quantile
    sam=case['sampler'];rargs=SimpleNamespace(sample_k=int(sam['k']),top_p=.95 if f32(.95)==sam['p'] else float(sam['p']),temperature=.6 if f32(.6)==sam['temperature'] else float(sam['temperature']),request_timeout=a.request_timeout)
    c=case['c'];bank=case['bank'];seed=case['seed'];outlen=case['outlen']
    def wave(url,i,length):
        t=time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            fs=[ex.submit(request,url,bank[i*c+j],seed+i*c+j,rargs,length) for j in range(c)];res=[f.result() for f in fs]
        return res,time.perf_counter()-t
    with server(case,mode,folder,a) as (url,audit):
        wave(url,0,a.warmup_output_len)
        if mode=='qrita':
            ev=witness(folder,read(a.model/'config.json')['vocab_size']);previous=case['src']/'speed/diagnostics.json';old=read(previous)['loaded'].get('fingerprint',{}) if previous.is_file() else {};prec=ev['precision']
            for key in ('vllm','torch','cuda'):
                if key in old:require(str(old[key])==str(prec[key]),'installed '+key+' differs from source measurement')
            write(folder/'backend_evidence.json',ev);before={}
        else:before=read(audit)['counts']
        write(folder/'gpu_before.json',gpu_snapshot());rs=[];elapsed=0.
        for i in range(1,case['waves']+1):
            x,t=wave(url,i,outlen);rs.extend(x);elapsed+=t;print(f'[qrita comparison] C={c} {mode} wave={i}/{case["waves"]}',flush=True)
        write(folder/'gpu_after.json',gpu_snapshot());fast=0;attempted=0
        if mode!='qrita':
            d=read(audit);after=d['counts'];delta=lambda k:after.get(k,0)-before.get(k,0)
            fast=c*delta(f'lighthead_runtime_m{c}_route0');attempted=c*delta(f'lighthead_runtime_m{c}_attempted')
            if mode=='proposed':require(fast>0 and attempted>0 and delta('lighthead_runtime_bad')==0,'proposed fast route not observed or audit bad')
            write(folder/'runtime_diagnostics.json',dict(loaded=d['loaded']['lighthead_runtime'],fast_tokens_observed=fast,attempted_tokens_observed=attempted,async_counts=True))
    ids=[r['token_ids'] for r in rs];tokens=sum(map(len,ids));require(tokens==c*case['waves']*outlen,'token count mismatch')
    write(folder/'tokens.json',ids);savecsv(folder/'requests.csv',[dict(request=i,**{k:v for k,v in r.items() if k!='token_ids'}) for i,r in enumerate(rs)])
    return dict(mode=mode,concurrency=c,tokens=tokens,elapsed_s=elapsed,tok_s=tokens/elapsed,mean_ttft_ms=statistics.mean(r['ttft_ms'] for r in rs),mean_tpot_ms=statistics.mean(r['tpot_ms'] for r in rs),p95_tpot_ms=quantile([r['tpot_ms'] for r in rs],.95),fast_tokens_observed=fast,attempted_tokens_observed=attempted)

def summary(rs):
    out=[]
    for c in sorted({int(r['concurrency']) for r in rs}):
        sel=[r for r in rs if int(r['concurrency'])==c];by={m:[r for r in sel if r['mode']==m] for m in MODES}
        if not all(by.values()):continue
        vals={m:statistics.median(float(r['tok_s']) for r in by[m]) for m in MODES}
        row=dict(C=c,legacy_tok_s=vals['legacy'],qrita_tok_s=vals['qrita'],proposed_tok_s=vals['proposed'],qrita_vs_legacy_pct=100*(vals['qrita']/vals['legacy']-1),proposed_vs_qrita_pct=100*(vals['proposed']/vals['qrita']-1),proposed_vs_legacy_pct=100*(vals['proposed']/vals['legacy']-1))
        for m in MODES:
            row[m+'_p95_tpot_ms']=statistics.median(float(r['p95_tpot_ms']) for r in by[m]);row[m+'_runs']=len(by[m]);row[m+'_measurement']='+'.join(sorted({r.get('measurement','unknown') for r in by[m]}))
        out.append(row)
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--source-pattern',required=True,help='e.g. eval135_llama31/live_c{c}');p.add_argument('--out',type=Path,required=True);p.add_argument('--concurrencies',nargs='+',type=int,default=list(MS),choices=MS);p.add_argument('--repeat',type=int,default=1);p.add_argument('--reuse-existing',action='store_true',help='time only Qrita; use historical legacy/proposed results, labeled');p.add_argument('--legacy-random-seed',type=int);p.add_argument('--legacy-input-len',type=int,default=128);p.add_argument('--warmup-output-len',type=int,default=64);p.add_argument('--port',type=int,default=8000);p.add_argument('--startup-timeout',type=int,default=3600);p.add_argument('--request-timeout',type=int,default=1800);a=p.parse_args()
    require(a.repeat>0 and len(set(a.concurrencies))==len(a.concurrencies) and '{c}' in a.source_pattern and a.warmup_output_len>=32,'invalid repeat/C/source/warmup')
    a.model=a.model.resolve();a.out=a.out.resolve();cases=[load_case(Path(a.source_pattern.format(c=c)),c,a) for c in a.concurrencies]
    a.out.mkdir(parents=True,exist_ok=False);write(a.out/'manifest.json',dict(complete=False,model=str(a.model),comparison='historical' if a.reuse_existing else 'fresh',repeat=a.repeat,concurrencies=a.concurrencies,source_pattern=a.source_pattern,warmup_output_len=a.warmup_output_len,notes='no cross-sampler token equality gate; prior qualified proposal only; seeded requests; Qrita uses stock filter with FlashInfer disabled'))
    rows=[]
    def add(r):rows.append(r);savecsv(a.out/'runs.csv',rows);savecsv(a.out/'comparison.csv',summary(rows))
    for case in cases:
        c=case['c'];root=a.out/f'c{c}';root.mkdir();write(root/'workload.json',dict(prompts=case['bank'],seed=case['seed'],waves=case['waves'],output_len=case['outlen'],origin=case['origin'],source=str(case['src']),sampler=case['sampler']))
        if a.reuse_existing:
            for m,k in [('legacy','stock'),('proposed','speed')]:
                r=case['rows'][k];add(dict(mode=m,concurrency=c,repeat=0,measurement='historical',tokens=int(r['total_tokens']),tok_s=float(r['output_tok_s']),mean_ttft_ms=float(r['mean_ttft_ms']),mean_tpot_ms=float(r['mean_tpot_ms']),p95_tpot_ms=float(r['p95_tpot_ms'])))
        for rep in range(a.repeat):
            order=['qrita'] if a.reuse_existing else list(MODES[rep%3:]+MODES[:rep%3]);rr=root/f'rep{rep+1}';rr.mkdir()
            for m in order:
                r=bench(case,m,rr/m,a);add(dict(**r,repeat=rep+1,measurement='fresh'));print(r,flush=True)
    mf=read(a.out/'manifest.json');mf['complete']=True;write(a.out/'manifest.json',mf)
    for r in summary(rows):print(r)
if __name__=='__main__':main()
