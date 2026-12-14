"""Create and launch a qualified LightHead vLLM plugin profile.
The profile replays audited engine options, not arbitrary engine arguments.
"""
import argparse,csv,json,os,shlex,subprocess,sys
from pathlib import Path
from lighthead.utils.common import write
from lighthead.integration.bootstrap import rn_assumptions_accepted


def read(p):return json.loads(Path(p).read_text())


def check_run(run,allow_paired_divergence=False):
    mf=read(run/'manifest.json');speed=run/'speed';cfg=read(speed/'config.json')
    if mf.get('complete') is not True or cfg.get('mode')!='speed':raise ValueError('completed audit + speed run required')
    with (run/'comparison.csv').open() as f:rows={x['mode']:x for x in csv.DictReader(f)}
    if not {'stock','audit','speed'}<=rows.keys() or any(int(rows[m]['audit_bad']) for m in ('audit','speed')):raise ValueError('clean Stock/Audit/Speed results required')
    paired=all(int(rows[m]['exact_sequences'])==int(rows[m]['total_sequences']) and int(rows[m]['matching_token_positions'])==int(rows[m]['total_tokens']) for m in ('audit','speed'))
    if not paired and not allow_paired_divergence:raise ValueError('paired generation diverged: investigate Stock repeat / first differing hidden states first; --allow-paired-divergence is experimental opt-in only')
    args=read(speed/'engine_args.json');tp=args['tensor_parallel_size'];c=args['max_num_seqs'];ms=list(range(1,c+1))
    if tp not in (1,2) or cfg['batch_sizes']!=ms or args['pipeline_parallel_size']!=1 or args['enable_batch_sharded_sampling'] is not False:raise ValueError('profile requires exact all-M graphs, TP1/2 PP1 and unsharded sampler')
    if tp==2:
        from .tensor_parallel.contract import validate_evidence
        if cfg.get('profile') or not cfg.get('staggered'):raise ValueError('profile requires uninstrumented dynamic TP2 run')
        for rank in range(2):
            d=read(speed/f'rank{rank}.json')
            if d.get('bad') or not d['meta'].get('ready') or d['meta'].get('collective_graph_shapes')!=ms or d['meta'].get('profiler_qualification') is not False:raise ValueError('missing TP2 speed graph qualification')
            z=read(Path(cfg['evidence'])/f'rank{rank}.json');validate_evidence(z,d['key'],ms,cfg['min_audit_batches'])
            if any(d['shapes'][str(m)].get('global_fast',0)<=0 for m in ms):raise ValueError('missing TP2 speed fast-path coverage')
    else:
        from lighthead.native.lt_backend.cache import read_entry
        d=read(speed/'diagnostics.json')['loaded']
        if d.get('ready') is not True or d.get('profiler_qualification') is not False or d.get('paths')!=ms:raise ValueError('missing qualified TP1 shapes')
        if any(read_entry(cfg['cache_dir'],d['fingerprint'],m,cfg) is None for m in ms):raise ValueError('missing TP1 audit cache')
        routes=read(speed/'routes.json')
        if any(routes[str(m)]['routes'][0]<=0 for m in ms):raise ValueError('missing TP1 speed fast-path coverage')
    return cfg,args,paired


def command(args,host='127.0.0.1',port=8000,name='lighthead-model'):
    cmd=['vllm','serve',str(args['model']),'--host',host,'--port',str(port),'--served-model-name',name]
    for k in ('dtype','tensor_parallel_size','pipeline_parallel_size','linear_backend','generation_config','max_num_seqs','max_num_batched_tokens','max_model_len','gpu_memory_utilization','kv_cache_memory_bytes','worker_extension_cls'):
        if k in args and args[k] is not None:cmd+=['--'+k.replace('_','-'),str(args[k])]
    for k in ('enable_prefix_caching','async_scheduling','enable_batch_sharded_sampling','enable_flashinfer_autotune'):
        if k in args:
            flag=k.replace('_','-')
            if args[k]:cmd+=['--'+flag]
            elif k.startswith('enable_'):cmd+=['--disable-'+flag[len('enable-'):]]
            else:cmd+=['--no-'+flag]
    if args.get('disable_flashinfer_autotune'):cmd+=['--disable-flashinfer-autotune']
    if args.get('enforce_eager'):cmd+=['--enforce-eager']
    elif 'compilation_config' in args:cmd+=['--compilation-config',json.dumps(args['compilation_config'],separators=(',',':'))]
    return cmd


def profile_env(config):
    return dict(VLLM_PLUGINS='lighthead',LIGHTHEAD_PLUGIN_CONFIG=str(config),LIGHTHEAD_BASE_MODE='stock',LIGHTHEAD_EXPLICIT_DIAGNOSTICS='1',LIGHTHEAD_FORCE_PYTORCH_SAMPLER='1',VLLM_USE_FLASHINFER_SAMPLER='0',CUBLAS_WORKSPACE_CONFIG=':4096:8',VLLM_MARLIN_USE_ATOMIC_ADD='0',VLLM_WORKER_MULTIPROC_METHOD='spawn',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')


def export_profile(run,out,allow_paired_divergence=False):
    run=Path(run).resolve();out=Path(out).resolve();cfg,args,paired=check_run(run,allow_paired_divergence)
    if not Path(args['model']).is_dir():raise ValueError('local model missing')
    out.mkdir(parents=True,exist_ok=False);runtime=out/'runtime';runtime.mkdir();cfg['root']=str(runtime);cfg['refresh_qualification']=False if args['tensor_parallel_size']==1 else cfg.get('refresh_qualification',False)
    # TP2 fingerprint includes all non-excluded top-level fields, so do not introduce TP1-only fields.
    if args['tensor_parallel_size']==2:cfg.pop('refresh_qualification',None)
    write(out/'runtime.json',cfg);write(out/'engine_args.json',args)
    env=profile_env(out/'runtime.json');write(out/'profile.json',dict(schema=1,tp=args['tensor_parallel_size'],source_run=str(run),paired_exact=paired,experimental_paired_divergence=not paired,environment=env,engine_args=args))
    lines=['#!/usr/bin/env bash','set -euo pipefail','unset LIGHTHEAD_RUNTIME_CONFIG LIGHTHEAD_TP_CONFIG LIGHTHEAD_CAPTURE_DIR LIGHTHEAD_TRACE_FILE VLLM_BATCH_INVARIANT VLLM_USE_V2_MODEL_RUNNER VLLM_HUMMING_INPUT_QUANT_CONFIG']
    lines += ['export '+k+'='+shlex.quote(v) for k,v in env.items()]
    # A standard vLLM serve command, no benchmark server and no patched vLLM files.
    lines += ['exec '+shlex.join(command(args))]
    script=out/'serve.sh';script.write_text('\n'.join(lines)+'\n');script.chmod(0o755)
    print('LightHead plugin profile:',out,'paired_exact=',paired,flush=True)
    if not paired:print('WARNING: experimental profile; paired generation mismatch unresolved.',flush=True)
    return out


def export_main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--from-run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--allow-paired-divergence',action='store_true');a=p.parse_args()
    try:export_profile(a.from_run,a.out,a.allow_paired_divergence)
    except (OSError,ValueError,KeyError,RuntimeError) as e:p.error(str(e))


def configure():
    p=argparse.ArgumentParser(description='Prepare assets, qualify every exact M, run Stock/Audit/Speed, export vLLM plugin profile.')
    p.add_argument('model');p.add_argument('--out',type=Path,required=True);p.add_argument('--tp',type=int,choices=[1,2],default=1);p.add_argument('--max-batch-size',type=int,choices=range(1,17),default=8);p.add_argument('--input-len',type=int,default=128);p.add_argument('--output-len',type=int,default=512);p.add_argument('--max-model-len',type=int);p.add_argument('--waves',type=int,default=4);p.add_argument('--seed',type=int,default=1270000);p.add_argument('--sample-k',type=int,default=20);p.add_argument('--seed-count',type=int,default=32);p.add_argument('--top-p',type=float,default=.95);p.add_argument('--temperature',type=float,default=.6);p.add_argument('--asset',type=Path);p.add_argument('--tp-capacity',type=int,default=1024);p.add_argument('--gpu-memory-utilization',type=float,default=.6);p.add_argument('--kv-cache-memory-bytes',type=int,default=4294967296);p.add_argument('--linear-backend',choices=['marlin','humming'],default='marlin');p.add_argument('--assume-rn',action='store_true');p.add_argument('--allow-paired-divergence',action='store_true');a=p.parse_args()
    if not(a.assume_rn or rn_assumptions_accepted()):p.error('read proof assumptions, then explicitly pass --assume-rn')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);root=out/'qualification'
    cmd=[sys.executable,'-m','lighthead','evaluate',a.model,str(root),'--tp',str(a.tp),'--target','e2e','--metric','all','--method','stock','lighthead','--dynamic-m','--e2e-harness','offline','--batch-sizes',str(a.max_batch_size),'--assume-rn']
    for k in ('input_len','output_len','waves','seed','sample_k','seed_count','top_p','temperature','gpu_memory_utilization','kv_cache_memory_bytes','linear_backend','tp_capacity'):
        cmd+=['--'+k.replace('_','-'),str(getattr(a,k))]
    if a.asset:cmd+=['--asset',str(a.asset.resolve())]
    if a.max_model_len is not None:cmd+=['--max-model-len',str(a.max_model_len)]
    env=os.environ.copy();env.pop('ASSET',None);env.pop('CAPTURE',None)
    for k in ('LIGHTHEAD_PLUGIN_CONFIG','LIGHTHEAD_RUNTIME_CONFIG','LIGHTHEAD_TP_CONFIG','LIGHTHEAD_CAPTURE_DIR','LIGHTHEAD_TRACE_FILE'):env.pop(k,None)
    subprocess.run(cmd,env=env,check=True)
    runs=list(root.glob(f'evaluations/*/e2e/live_c{a.max_batch_size}'))
    if len(runs)!=1:p.error('expected one completed qualification run')
    try:export_profile(runs[0],out/'profile',a.allow_paired_divergence)
    except (ValueError,OSError,RuntimeError,KeyError) as e:p.error(f'{e}; results preserved at {runs[0]}')


def serve():
    # Backward-compatible legacy HTTP launcher.
    if '--from-run' in sys.argv[1:]:
        from .serve import main
        return main()
    p=argparse.ArgumentParser(description='Launch qualified profile via standard vllm serve.');p.add_argument('--config',type=Path,required=True);p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8000);p.add_argument('--served-model-name',default='lighthead-model');a=p.parse_args()
    root=a.config.resolve();meta=read(root/'profile.json');args=read(root/'engine_args.json')
    if args!=meta['engine_args'] or meta['schema']!=1:p.error('profile engine settings changed; reconfigure')
    env=os.environ.copy()
    for k in ('LIGHTHEAD_RUNTIME_CONFIG','LIGHTHEAD_TP_CONFIG','LIGHTHEAD_CAPTURE_DIR','LIGHTHEAD_TRACE_FILE','VLLM_BATCH_INVARIANT','VLLM_USE_V2_MODEL_RUNNER','VLLM_HUMMING_INPUT_QUANT_CONFIG'):env.pop(k,None)
    env.update(profile_env(root/'runtime.json'))
    if not meta['paired_exact']:print('WARNING: experimental profile; paired divergence unresolved.',flush=True)
    cmd=command(args,a.host,a.port,a.served_model_name);os.execvpe(cmd[0],cmd,env)

if __name__=='__main__':configure()
