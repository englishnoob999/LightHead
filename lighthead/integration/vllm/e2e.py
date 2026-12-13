"""Live paired request driver, audit gate before speed. Reuse HTTP benchmark HTTP request and conditional fallback server."""
import argparse,os,json,random,statistics,time,concurrent.futures
from pathlib import Path
from lighthead.utils.common import write,csvwrite,quantile,gpu_snapshot
from lighthead.sampling.policy import f32
from lighthead.native.audit_gate.gate import qualified_ms
from lighthead.native.lt_backend.cache import publish,revoke
from lighthead.native.lt_backend.gate import geometry

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','asset','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--assume-native-rn',action='store_true');p.add_argument('--assume-humming-rn',action='store_true');p.add_argument('--modes',default='stock,audit,speed');p.add_argument('--concurrency',type=int,default=1);p.add_argument('--batch-sizes',type=int,nargs='+',default=[1,2,4,8,16]);p.add_argument('--waves',type=int,default=4);p.add_argument('--input-len',type=int,default=128);p.add_argument('--output-len',type=int,default=256);p.add_argument('--max-model-len',type=int);p.add_argument('--warmup-output-len',type=int,default=64);p.add_argument('--seed',type=int,default=120);p.add_argument('--sample-k',type=int,default=20);p.add_argument('--seed-count',type=int,default=32);p.add_argument('--top-p',type=float,default=.95);p.add_argument('--temperature',type=float,default=.6);p.add_argument('--audit-min-batches',type=int,default=32);p.add_argument('--variant',default='progressive_int5');p.add_argument('--capacity-policy',choices=['all'],default='all');p.add_argument('--seed-backend',choices=['hierarchical','torch'],default='hierarchical');p.add_argument('--pipeline',choices=['optimized','split'],default='optimized');p.add_argument('--policy',choices=['qualified','interval'],default='qualified');p.add_argument('--bound-group',type=int,default=256);p.add_argument('--ctas',type=int,default=512);p.add_argument('--warps',type=int,choices=[4,8],default=4);p.add_argument('--capacities',nargs='+',type=int,default=None);p.add_argument('--probes',type=int,default=8);p.add_argument('--port',type=int,default=8000);p.add_argument('--startup-timeout',type=int,default=3600);p.add_argument('--request-timeout',type=int,default=1800);p.add_argument('--gpu-memory-utilization',type=float,default=.85);p.add_argument('--kv-cache-memory-bytes',type=int,default=4294967296);p.add_argument('--linear-backend',choices=['marlin','humming'],default='marlin');p.add_argument('--head-group',type=int,default=128)
    p.add_argument('--cache-dir',type=Path,default=Path('cache/lighthead/native_dispatch'));p.add_argument('--refresh-qualification',action='store_true')
    p.add_argument('--lt-full-algos',type=int,default=32);p.add_argument('--lt-workspace-mib',type=int,default=4)
    p.add_argument('--tuning-plan',type=Path,help='optional Humming autotune plan; default uses Humming heuristics');p.add_argument('--dispatch-plan',type=Path)
    p.add_argument('--c1-trace-evidence',type=Path,help='completed C1 MoE trace directory, same settings and workload')
    p.add_argument('--offline',action='store_true');p.add_argument('--staggered',action='store_true');p.add_argument('--prompts',type=Path,help='JSON list of actual prompts; default multilingual built-ins');p.add_argument('--random-input',action='store_true',help='old random token benchmark');a=p.parse_args();modes=a.modes.split(',');a.nsys=False;a.cache_dir=a.cache_dir.resolve()
    if not(a.assume_native_rn and a.assume_humming_rn):p.error('read PROOF.md; explicit RN assumptions required')
    if modes not in (['stock'],['stock','audit'],['stock','audit','speed'],['stock','speed']) or not(1<=a.concurrency<=128 and 1<=a.sample_k<=a.seed_count<=256 and 0<a.top_p<=1 and a.temperature>0 and all(1<=m<=16 for m in a.batch_sizes) and a.audit_min_batches>0 and a.waves>0 and a.output_len>=64 and a.input_len>=2 and (a.capacities is None or 0<min(a.capacities)<=max(a.capacities)<=4096) and a.probes>0 and a.warmup_output_len>=32 and a.ctas>0 and a.bound_group>0):p.error('invalid parameters; use stock,audit[,speed] or stock,speed with persistent evidence')
    from lighthead.integration.graph_runtime.server import server
    from lighthead.benchmarks.http.run import request
    a.model=a.model.resolve();a.asset=a.asset.resolve();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=False)
    c=json.loads((a.model/'config.json').read_text());
    from .contract import validate_config
    validate_config(c)
    if a.offline and a.c1_trace_evidence:p.error('C1 trace evidence requires legacy HTTP harness')
    if a.staggered and sorted(set(a.batch_sizes))!=list(range(1,a.concurrency+1)):p.error('dynamic M requires all exact shapes 1..C')
    if a.c1_trace_evidence and not(c['model_type']=='qwen3_moe' and a.concurrency==1 and modes!=['stock']):p.error('C1 trace evidence requires MoE C1 validation or speed')
    if modes!=['stock'] and not a.asset.is_file():p.error('matching model-specific asset required')
    a.capacities=a.capacities or geometry(c['vocab_size'],a.sample_k,a.seed_count,max(m for m in a.batch_sizes if m<=a.concurrency))
    if any(z<a.sample_k or z>c['vocab_size'] for z in a.capacities):p.error('capacity outside sampler/vocabulary range')
    from .workload import bank_tokens
    bank=bank_tokens(a,c,(a.waves+1)*a.concurrency)
    write(a.out/'workload.json',dict(prompts=bank,seed=a.seed,random_input=a.random_input))
    for key in list(os.environ):
        if key.startswith(('HS','LIGHTHEAD_')) and (key.endswith('_CONFIG') or key.endswith('_PROFILE') or key.startswith(('HS068_','HS069_','HS071_','HS072_','HS073_','HS074_','HS075_','HS076_'))):os.environ.pop(key,None)
    os.environ.update(VLLM_USE_FLASHINFER_SAMPLER='0',LIGHTHEAD_FORCE_PYTORCH_SAMPLER='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',VLLM_MARLIN_USE_ATOMIC_ADD='0');os.environ.pop('VLLM_BATCH_INVARIANT',None)
    max_len=a.max_model_len or max(1024,a.input_len+max(a.output_len,a.warmup_output_len)+32);
    if max_len<a.input_len+max(a.output_len,a.warmup_output_len):p.error('context limit too small')
    rows=[];base=None;qualification=a.out/'qualification.json';settings=dict(dynamic_capacity=True,lt_native=True,lt_full_algos=a.lt_full_algos,lt_workspace_mib=a.lt_workspace_mib,asset=str(a.asset),variant=a.variant,capacity_policy=a.capacity_policy,seed_backend=a.seed_backend,pipeline=a.pipeline,policy=a.policy,batch_sizes=sorted(set(m for m in a.batch_sizes if m<=a.concurrency)),bound_group=a.bound_group,ctas=a.ctas,warps=a.warps,capacities=sorted(set(a.capacities)),probes=a.probes,seed_count=a.seed_count,assume_native_rn=True,assume_humming_rn=True,sampler=dict(k=a.sample_k,p=f32(a.top_p),temperature=f32(a.temperature)),linear_backend=a.linear_backend)
    from lighthead.utils.common import sha
    from lighthead.tuning.runtime import plan_digest
    if a.tuning_plan is not None:
        a.tuning_plan=a.tuning_plan.resolve()
        if not a.tuning_plan.is_file():p.error('missing tuning plan')
    if a.dispatch_plan is not None:
        a.dispatch_plan=a.dispatch_plan.resolve()
        if not a.dispatch_plan.is_file():p.error('missing dispatch plan')
    elif modes!=['stock']:p.error('missing dispatch plan')
    settings.update(humming_tune=bool(a.tuning_plan),humming_native_path=True,conditional_dispatch=True,multimodel_support=True,tuning_plan=str(a.tuning_plan) if a.tuning_plan else None,tuning_plan_sha=plan_digest(a.tuning_plan),dispatch_plan=str(a.dispatch_plan) if a.dispatch_plan else None,dispatch_plan_sha=sha(a.dispatch_plan) if a.dispatch_plan else None)
    if a.lt_full_algos<1 or a.lt_workspace_mib<0:p.error('invalid Lt options')
    if not settings['batch_sizes']:p.error('no eligible graph M')
    write(a.out/'manifest.json',dict(complete=False,settings=settings,cache_dir=str(a.cache_dir),modes=modes,staggered=a.staggered,harness='offline_llm_generate' if a.offline else 'http'))
    def wave(url,i,length):
        start=time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
            fs=[ex.submit(request,url,bank[i*a.concurrency+j],a.seed+i*a.concurrency+j,a,max(1,(j+1)*length//a.concurrency) if a.staggered else length) for j in range(a.concurrency)];rr=[f.result() for f in fs]
        return rr,time.perf_counter()-start
    evidence=None
    try:
        for mode in modes:
            folder=a.out/mode;folder.mkdir();config=folder/'config.json';write(config,dict(**settings,mode=mode,root=str(folder),audit_file=str(qualification),cache_dir=str(a.cache_dir),refresh_qualification=a.refresh_qualification,audit_min_batches=a.audit_min_batches));os.environ['LIGHTHEAD_RUNTIME_CONFIG']=str(config)
            from .offline import session,read_wave
            ctx=session(a,folder,config) if a.offline else server(a,folder/'server',mode='stock',max_len=max_len,concurrency=a.concurrency,execution='graph')
            with ctx as (url,log):
                get_wave=(lambda i,l:read_wave(url,log,i)) if a.offline else (lambda i,l:wave(url,i,l))
                initial=json.loads(log.read_text());meta=initial['loaded'].get('lighthead_runtime',{})
                if meta.get('mode')!=mode or not meta.get('ready') or meta.get('lt_native') is not True or meta.get('humming_native_path') is not True or meta.get('conditional_dispatch') is not True or meta.get('multimodel_support') is not True:raise RuntimeError('LightHead runtime hook missing; install LightHead with pip install -e . --no-deps')
                if mode=='speed' and meta.get('profiler_qualification') is not False:raise RuntimeError('LightHead runtime speed must not run qualification profiler')
                get_wave(0,a.warmup_output_len);before=json.loads(log.read_text())['counts'];rr=[];elapsed=0.
                if not a.offline:write(folder/'gpu_before.json',gpu_snapshot())
                audit_waves=[];prev=before
                for i in range(1,a.waves+1):
                    r,t=get_wave(i,a.output_len);rr.extend(r);elapsed+=t
                    if mode=='audit':
                        now=json.loads(log.read_text())['counts']
                        def diff(k):return now.get(k,0)-prev.get(k,0)
                        attempted=sum(m*diff(f'lighthead_runtime_m{m}_attempted') for m in settings['batch_sizes'])
                        routes=[sum(m*diff(f'lighthead_runtime_m{m}_route{j}') for m in settings['batch_sizes']) for j in range(5)]
                        audit_waves.append(dict(wave=i,output_tokens=sum(len(x['token_ids']) for x in r),attempted=attempted,fast=routes[0],fallback=sum(routes[1:]),audit_bad=diff('lighthead_runtime_bad'),**{f'route{j}':v for j,v in enumerate(routes)}));prev=now
                        csvwrite(folder/'audit_waves.csv',audit_waves)
                    print('[e2e]',mode,i,a.waves,flush=True)
                # Offline snapshots are exact; legacy HTTP speed snapshots may lag.
                after=json.loads(log.read_text())['counts'];meta=json.loads(log.read_text())['loaded']['lighthead_runtime']
                if not a.offline:write(folder/'gpu_after.json',gpu_snapshot())
            ids=[r['token_ids'] for r in rr];write(folder/'tokens.json',ids);csvwrite(folder/'requests.csv',[dict(request=i,**{k:v for k,v in r.items() if k!='token_ids'}) for i,r in enumerate(rr)])
            if base is None:base=ids
            exact=sum(x==y for x,y in zip(ids,base));matches=sum(sum(i==j for i,j in zip(x,y)) for x,y in zip(ids,base));tokens=sum(len(x) for x in ids)
            def delta(k):return after.get(k,0)-before.get(k,0)
            ms={str(m):dict(seen=delta(f'lighthead_runtime_seen_m{m}'),bypass=delta(f'lighthead_runtime_bypass_m{m}'),attempted=delta(f'lighthead_runtime_m{m}_attempted'),audited=delta(f'lighthead_runtime_m{m}_audited'),routes=[delta(f'lighthead_runtime_m{m}_route{i}') for i in range(5)]) for m in settings['batch_sizes']}
            row=dict(mode=mode,variant=a.variant,capacity_policy=a.capacity_policy,concurrency=a.concurrency,output_tok_s=tokens/elapsed,harness='offline_llm_generate' if a.offline else 'http',staggered=a.staggered,mean_ttft_ms=None if a.offline else statistics.mean(x['ttft_ms'] for x in rr),mean_tpot_ms=None if a.offline else statistics.mean(x['tpot_ms'] for x in rr),p95_tpot_ms=None if a.offline else quantile([x['tpot_ms'] for x in rr],.95),exact_sequences=exact,total_sequences=len(ids),matching_token_positions=matches,total_tokens=tokens,attempted_tokens=sum(int(m)*z['attempted'] for m,z in ms.items()),audit_bad=delta('lighthead_runtime_bad'));row['fast_tokens_observed']=sum(int(m)*z['routes'][0] for m,z in ms.items());row['fast_fraction_observed']=row['fast_tokens_observed']/tokens;row['route_counts_async']=mode=='speed' and not a.offline;row['profiler_qualification']=meta.get('profiler_qualification',False);row['cache_hit_ms']=json.dumps(meta.get('cache_hit_ms',[]));row['profiled_ms']=json.dumps(meta.get('profiled_ms',[]));row['speedup_vs_stock']=row['output_tok_s']/(rows[0]['output_tok_s'] if rows else row['output_tok_s']);rows.append(row);csvwrite(a.out/'comparison.csv',rows);write(folder/'routes.json',ms);write(folder/'diagnostics.json',dict(counts={k:delta(k) for k in after if k.startswith('lighthead_runtime_')},loaded=meta,note='Timed waves; RPC after generation' if a.offline else 'Speed route snapshots are asynchronous and may lag; audit counts exact for eligible calls.'))
            if mode!='stock':
                cap_rows=[]
                for sm,caps in meta['selected_caps'].items():
                    for cap in [0]+caps:
                        cap_rows.append(dict(m=int(sm),capacity=cap,enabled=cap in meta['enabled_caps'][sm],seed_capacity=meta['seed_caps'][sm],selected=delta(f'lighthead_runtime_m{sm}_cap{cap}_selected'),fast=delta(f'lighthead_runtime_m{sm}_cap{cap}_fast')))
                csvwrite(folder/'capacities.csv',cap_rows)
            if mode=='audit':
                good=qualified_ms(ms,a.audit_min_batches)
                if a.c1_trace_evidence:
                    from .c1_gate import check_evidence
                    evidence=check_evidence(a.c1_trace_evidence,settings=settings,fingerprint=meta['fingerprint'],bank=[dict(seed=a.seed+i,prompt=x) for i,x in enumerate(bank)],model=a.model,output_len=a.output_len,warmup_len=a.warmup_output_len,gpu_mem=a.gpu_memory_utilization,kv_bytes=a.kv_cache_memory_bytes,require_speed=True)
                    write(a.out/'c1_trace_evidence.json',evidence)
                if a.concurrency==1 and ids!=base and evidence is None:
                    revoke(a.cache_dir,meta['fingerprint'],1)
                    raise RuntimeError('C1 audit generation mismatch; cache revoked; inspect tokens.json')
                if row['audit_bad'] or not good or (a.staggered and good!=settings['batch_sizes']) or not row['attempted_tokens']:raise RuntimeError('live audit missing eligible fast samples or mismatched; see routes.json')
                # Cross-run generation may diverge because dynamic batch shapes differ.
                # Per-step reference audit is the gate; paired exact is separately reported.
                write(qualification,dict(complete=True,fingerprint=meta['fingerprint'],qualified_ms=good,qualification=meta['qualification'],selected_caps=meta['selected_caps'],per_shape=ms,paired_tokens_match=matches==tokens,c1_trace_evidence=evidence,notes='per-step audit only; not an all-input proof. Speed reuses profiler qualification, no qualification profiler.'))
                cache_files=[]
                for m in good:
                    cache_files.append(publish(a.cache_dir,meta['fingerprint'],m,dict(settings,audit_min_batches=a.audit_min_batches),meta['qualification'][str(m)],meta['selected_caps'][str(m)],ms[str(m)],audit_bad=row['audit_bad'],paired_c1_ok=(a.concurrency!=1 or ids==base),c1_trace_evidence=evidence,capacity_audit={str(c):delta(f'lighthead_runtime_m{m}_cap{c}_fast') for c in meta['selected_caps'][str(m)]}))
                write(a.out/'cache_published.json',cache_files)
            if mode=='speed' and row['profiler_qualification']:raise RuntimeError('LightHead runtime profiler qualification unexpectedly used in speed')
            if mode=='speed' and a.c1_trace_evidence and evidence is None:
                from .c1_gate import check_evidence
                evidence=check_evidence(a.c1_trace_evidence,settings=settings,fingerprint=meta['fingerprint'],bank=[dict(seed=a.seed+i,prompt=x) for i,x in enumerate(bank)],model=a.model,output_len=a.output_len,warmup_len=a.warmup_output_len,gpu_mem=a.gpu_memory_utilization,kv_bytes=a.kv_cache_memory_bytes,require_speed=True)
                write(a.out/'c1_trace_evidence.json',evidence)
            if mode=='speed' and a.concurrency==1 and ids!=base and evidence is None:
                revoke(a.cache_dir,meta['fingerprint'],1)
                raise RuntimeError('C1 speed generation mismatch; cache revoked; inspect tokens.json')
            if mode=='speed' and (not row['attempted_tokens'] or sum(z['routes'][0] for z in ms.values())<=0):raise RuntimeError('no fast route observed; inspect routes.json (async counts may lag)')
            print(row,flush=True)
        write(a.out/'manifest.json',dict(complete=True,settings=settings,rows=rows,cache_dir=str(a.cache_dir),modes=modes,c1_trace_evidence=evidence,staggered=a.staggered,harness='offline_llm_generate' if a.offline else 'http'))
    finally:os.environ.pop('LIGHTHEAD_RUNTIME_CONFIG',None)
if __name__=='__main__':main()
