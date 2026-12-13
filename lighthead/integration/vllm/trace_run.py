"""Independent stock/optimized reproducibility experiment using unchanged live validation."""
import argparse,json,os,random,subprocess,sys,time,signal
from pathlib import Path
from lighthead.sampling.policy import f32
from lighthead.native.audit_gate.gate import qualified_ms
from lighthead.utils.common import write
from lighthead.native.lt_backend.cache import publish
from lighthead.native.lt_backend.gate import geometry
from lighthead.benchmarks.reproducibility.compare import report,read_trace,fixed_check

RUNS=('stock1','stock2','audit','speed1','speed2')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','asset','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--assume-native-rn',action='store_true');p.add_argument('--assume-humming-rn',action='store_true')
    p.add_argument('--capacities',nargs='+',type=int);p.add_argument('--capacity-policy',choices=['all'],default='all');p.add_argument('--schedule',choices=['http','fixed'],default='http');p.add_argument('--trace',action='store_true');p.add_argument('--runs',nargs='+',choices=RUNS,default=list(RUNS))
    p.add_argument('--concurrency',type=int,default=4);p.add_argument('--batch-sizes',nargs='+',type=int,default=None);p.add_argument('--waves',type=int,default=4);p.add_argument('--input-len',type=int,default=128);p.add_argument('--output-len',type=int,default=512);p.add_argument('--warmup-output-len',type=int,default=64);p.add_argument('--seed',type=int,default=120);p.add_argument('--sample-k',type=int,default=20);p.add_argument('--seed-count',type=int,default=32);p.add_argument('--top-p',type=float,default=.95);p.add_argument('--temperature',type=float,default=.6);p.add_argument('--audit-min-batches',type=int,default=32);p.add_argument('--port',type=int,default=8000);p.add_argument('--startup-timeout',type=int,default=3600);p.add_argument('--request-timeout',type=int,default=1800);p.add_argument('--gpu-memory-utilization',type=float,default=.60);p.add_argument('--kv-cache-memory-bytes',type=int,default=4294967296);p.add_argument('--linear-backend',choices=['marlin','humming'],default='marlin');p.add_argument('--head-group',type=int,default=128);p.add_argument('--probes',type=int,default=8)
    p.add_argument('--policy',choices=['qualified','interval'],default='qualified');p.add_argument('--lt-full-algos',type=int,default=32);p.add_argument('--lt-workspace-mib',type=int,default=4)
    p.add_argument('--tuning-plan',type=Path,help='optional Humming autotune plan; default uses Humming heuristics');p.add_argument('--dispatch-plan',type=Path,required=True)
    p.add_argument('--c1-moe-trace-gate',action='store_true',help='allow only trace-proven C1 MoE hidden-state divergence')
    p.add_argument('--prompts',type=Path,help='JSON list of actual prompts; default multilingual built-ins');p.add_argument('--random-input',action='store_true',help='old random token benchmark');p.add_argument('--variant',default='progressive_int5');p.add_argument('--pipeline',choices=['optimized','split'],default='optimized');p.add_argument('--seed-backend',choices=['hierarchical','torch'],default='hierarchical');p.add_argument('--ctas',type=int,default=512);p.add_argument('--warps',type=int,choices=[4,8],default=4);p.add_argument('--bound-group',type=int,default=256);a=p.parse_args();a.batch_sizes=a.batch_sizes or [a.concurrency];a.model=a.model.resolve();a.asset=a.asset.resolve();a.out=a.out.resolve()
    if not(a.assume_native_rn and a.assume_humming_rn):p.error('explicit grouped directed bounds RN assumptions required')
    if len(set(a.runs))!=len(a.runs) or a.runs[0]!='stock1' or any(x.startswith('speed') and ('audit' not in a.runs or a.runs.index('audit')>a.runs.index(x)) for x in a.runs):p.error('stock1 first; audit before speed; unique runs')
    if not(1<=a.concurrency<=16 and a.waves>=1 and a.input_len>=2 and a.output_len>=64 and a.warmup_output_len>=32 and 1<=a.sample_k<=a.seed_count<=256 and 0<a.top_p<=1 and a.temperature>0 and a.audit_min_batches>0 and a.probes>0 and all(1<=m<=16 for m in a.batch_sizes)):p.error('invalid parameters')
    c=json.loads((a.model/'config.json').read_text());
    from .contract import validate_config
    validate_config(c)
    if a.c1_moe_trace_gate and not(c['model_type']=='qwen3_moe' and a.concurrency==1 and a.trace and a.schedule=='http' and a.runs==['stock1','stock2','audit','speed1']):p.error('C1 MoE trace gate requires C1 HTTP trace with stock1 stock2 audit speed1')
    if not a.asset.is_file():p.error('matching model-specific asset required')
    a.out.mkdir(parents=True,exist_ok=False)
    from .workload import bank_tokens
    bank=[dict(seed=a.seed+i,prompt=x) for i,x in enumerate(bank_tokens(a,c,(a.waves+1)*a.concurrency))]
    settings=dict(dynamic_capacity=True,lt_native=True,lt_full_algos=a.lt_full_algos,lt_workspace_mib=a.lt_workspace_mib,asset=str(a.asset),variant=a.variant,capacity_policy=a.capacity_policy,seed_backend=a.seed_backend,pipeline=a.pipeline,policy=a.policy,batch_sizes=sorted(set(m for m in a.batch_sizes if m<=a.concurrency)),bound_group=a.bound_group,ctas=a.ctas,warps=a.warps,capacities=sorted(set(a.capacities or geometry(c['vocab_size'],a.sample_k,a.seed_count,max(m for m in a.batch_sizes if m<=a.concurrency)))),probes=a.probes,seed_count=a.seed_count,assume_native_rn=True,assume_humming_rn=True,sampler=dict(k=a.sample_k,p=f32(a.top_p),temperature=f32(a.temperature)),linear_backend=a.linear_backend)
    if any(z<a.sample_k or z>min(4096,c['vocab_size']) for z in settings['capacities']):p.error('invalid capacities')
    from lighthead.utils.common import sha
    from lighthead.tuning.runtime import plan_digest
    if a.tuning_plan is not None:
        a.tuning_plan=a.tuning_plan.resolve()
        if not a.tuning_plan.is_file():p.error('missing tuning plan')
    a.dispatch_plan=a.dispatch_plan.resolve()
    if not a.dispatch_plan.is_file():p.error('missing dispatch plan')
    settings.update(humming_tune=bool(a.tuning_plan),humming_native_path=True,conditional_dispatch=True,multimodel_support=True,tuning_plan=str(a.tuning_plan) if a.tuning_plan else None,tuning_plan_sha=plan_digest(a.tuning_plan),dispatch_plan=str(a.dispatch_plan),dispatch_plan_sha=sha(a.dispatch_plan))
    if a.lt_full_algos<1 or a.lt_workspace_mib<0:p.error('invalid Lt options')
    if not settings['batch_sizes']:p.error('no eligible M')
    manifest=dict(complete=False,schedule=a.schedule,trace=bool(a.trace or a.schedule=='fixed'),concurrency=a.concurrency,runs=a.runs,settings=settings,requests=bank[a.concurrency:],warmup=bank[:a.concurrency],args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},states=[])
    write(a.out/'manifest.json',manifest)
    env=os.environ.copy()
    for k in list(env):
        if k.startswith(('HS','LIGHTHEAD_')) and (k.endswith('_CONFIG') or k.endswith('_PROFILE') or k.startswith(('HS068_','HS069_','HS071_','HS072_','HS073_','HS074_','HS075_','HS076_')) or k=='LIGHTHEAD_TRACE_FILE'):env.pop(k,None)
    env.update(VLLM_USE_FLASHINFER_SAMPLER='0',LIGHTHEAD_FORCE_PYTORCH_SAMPLER='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',VLLM_MARLIN_USE_ATOMIC_ADD='0');env.pop('VLLM_BATCH_INVARIANT',None)
    evidence=None; evidence_key=None
    try:
        for name in a.runs:
            mode='stock' if name.startswith('stock') else 'speed' if name.startswith('speed') else 'audit'
            folder=a.out/name;folder.mkdir();write(folder/'config.json',dict(**settings,mode=mode,root=str(folder),audit_file=str(a.out/'qualification.json'),cache_dir=str(a.out/'diagnostic_cache'),refresh_qualification=False,audit_min_batches=a.audit_min_batches))
            e=dict(env,LIGHTHEAD_RUNTIME_CONFIG=str(folder/'config.json'))
            if manifest['trace']:e['LIGHTHEAD_TRACE_FILE']=str(folder/'trace.jsonl')
            print('[trace]',name,a.schedule,'trace=',manifest['trace'],flush=True)
            # Separate processes, including each repeat; no profiler contamination of speed.
            cmd=[sys.executable,'-u','-m','lighthead.benchmarks.reproducibility.worker',str(a.out),name]
            with (folder/'worker.log').open('w') as log:
                process=subprocess.Popen(cmd,env=e,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:rc=process.wait()
                except BaseException:
                    try:os.killpg(process.pid,signal.SIGTERM);process.wait(timeout=30)
                    except (OSError,subprocess.TimeoutExpired):
                        try:os.killpg(process.pid,signal.SIGKILL)
                        except OSError:pass
                    raise
            manifest['states'].append(dict(run=name,returncode=rc));write(a.out/'manifest.json',manifest)
            if rc:raise RuntimeError(f'{name} failed; inspect {folder}/worker.log and server/server.log')
            d=json.loads((folder/'diagnostics.json').read_text());print('[trace]',name,'audit_bad=',d['audit_bad'],'attempts=',d['attempted_batches'],'profiled=',d['profiler_qualification'],flush=True)
            if manifest['trace']:
                ids=json.loads((folder/'tokens.json').read_text());tr,cov=read_trace(folder/'trace.jsonl',manifest['requests'],ids)
                print('[trace] trace coverage',name,cov,flush=True)
                if not cov.get('complete'):raise RuntimeError(f'{name}: trace coverage incomplete; no attribution allowed')
                if mode!='stock' and not cov.get('shadow_checked'):raise RuntimeError(f'{name}: no measured same-state shadow comparisons')
                if a.schedule=='fixed':print('[trace] fixed batch check',fixed_check(tr,manifest['requests'],ids,a.concurrency),flush=True)
            if mode!='stock':
                if d['loaded'].get('lt_native') is not True or d['loaded'].get('humming_native_path') is not True or d['loaded'].get('conditional_dispatch') is not True or d['loaded'].get('multimodel_support') is not True:raise RuntimeError('conditional dispatch hook missing')
                before=json.loads((folder/'before.json').read_text())['counts'];after=json.loads((folder/'after.json').read_text())['counts']
            if mode=='audit':
                good=qualified_ms(d['per_shape'],a.audit_min_batches);meta=d['loaded']
                if d['audit_bad'] or not good:raise RuntimeError('audit gate failed: no clean qualified M; speed not started')
                # Unlike the production benchmark, keep cross-run mismatch as a diagnostic result.
                # Diagnostic cache only; report C1 mismatch and stop before speed.
                base=json.loads((a.out/'stock1/tokens.json').read_text());actual=json.loads((folder/'tokens.json').read_text())
                evidence=None
                if a.c1_moe_trace_gate:
                    from .c1_gate import check_evidence
                    evidence=check_evidence(a.out,settings=settings,fingerprint=meta['fingerprint'],bank=bank,model=a.model,output_len=a.output_len,warmup_len=a.warmup_output_len,gpu_mem=a.gpu_memory_utilization,kv_bytes=a.kv_cache_memory_bytes,require_speed=False)
                    evidence_key=meta['fingerprint'];write(a.out/'c1_audit_evidence.json',evidence)
                if a.concurrency==1 and base!=actual and evidence is None:raise RuntimeError('C1 audit output differs from stock; speed not started')
                write(a.out/'qualification.json',dict(complete=True,fingerprint=meta['fingerprint'],qualified_ms=good,qualification=meta['qualification'],selected_caps=meta['selected_caps'],per_shape=d['per_shape'],paired_tokens_match=base==actual,notes='diagnostic live validation per-step audit; isolated cache only'))
                for m in good:
                    publish(a.out/'diagnostic_cache',meta['fingerprint'],m,dict(settings,audit_min_batches=a.audit_min_batches),meta['qualification'][str(m)],meta['selected_caps'][str(m)],d['per_shape'][str(m)],audit_bad=d['audit_bad'],paired_c1_ok=(a.concurrency!=1 or base==actual),c1_trace_evidence=evidence,capacity_audit={str(c):after.get(f'lighthead_runtime_m{m}_cap{c}_fast',0)-before.get(f'lighthead_runtime_m{m}_cap{c}_fast',0) for c in meta['selected_caps'][str(m)]})
            if mode=='speed' and (d['profiler_qualification'] is not False or not d['attempted_batches']):raise RuntimeError('speed missing qualified path or profiler unexpectedly enabled')
        if a.c1_moe_trace_gate:
            from .c1_gate import check_evidence
            evidence=check_evidence(a.out,settings=settings,fingerprint=d['loaded']['fingerprint'],bank=bank,model=a.model,output_len=a.output_len,warmup_len=a.warmup_output_len,gpu_mem=a.gpu_memory_utilization,kv_bytes=a.kv_cache_memory_bytes,require_speed=True,allow_incomplete=True)
            write(a.out/'c1_trace_evidence.json',evidence)
        manifest['complete']=True
    except BaseException:
        if evidence_key is not None:
            from lighthead.native.lt_backend.cache import revoke
            revoke(a.out/'diagnostic_cache',evidence_key,1)
        raise
    finally:
        write(a.out/'manifest.json',manifest);report(a.out)
if __name__=='__main__':main()
