"""Standalone head evaluation: independently select methods, tasks and metrics."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
from lighthead.benchmarks.head_eval import TASKS
from lighthead.utils.common import write,sha
from lighthead.data.model_cache import resolve_model,enabled
from lighthead.quantization.ablation import QuantizationOptions
from lighthead.integration.bootstrap import rn_assumptions_accepted


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',nargs='?',default=os.getenv('MODEL_ID','JunHowie/Qwen3-8B-GPTQ-Int4'));p.add_argument('run_root',nargs='?',default=os.getenv('RUN_ROOT'))
    p.add_argument('--revision',default=os.getenv('MODEL_REVISION','main'));p.add_argument('--target',choices=['head'],default='head',help='E2E: scripts/benchmark_speed.py');p.add_argument('--metric',choices=['speed','accuracy','all'],default='all')
    p.add_argument('--method',nargs='+',choices=['stock','lighthead','qrita','flashsampling','all'],default=['lighthead','stock']);p.add_argument('--suite',choices=['auto','topk','greedy','filtered','categorical','all'],default='auto')
    p.add_argument('--tensor-parallel-size','--tp',type=int,choices=[1],default=1);p.add_argument('--activation-weighting',action=argparse.BooleanOptionalAction,default=True);p.add_argument('--diagonal-scaling',action=argparse.BooleanOptionalAction,default=True);p.add_argument('--batch-sizes',type=int,nargs='+',default=[1,2,4,8,16]);p.add_argument('--humming-autotune',action=argparse.BooleanOptionalAction,default=enabled('LIGHTHEAD_HUMMING_AUTOTUNE'));p.add_argument('--dispatch-search',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--base-bits',type=int,choices=range(3,8),default=5,help='base LM-head weight precision')
    p.add_argument('--quant-objective',choices=['l2','l3','l4','maxabs'],default='l3')
    p.add_argument('--residual-stages',type=int,choices=[2,3],default=3);p.add_argument('--fused-refinement',action=argparse.BooleanOptionalAction,default=True);p.add_argument('--hierarchical-seed',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--policy',choices=['qualified','interval'],default='qualified');p.add_argument('--ctas',type=int);p.add_argument('--warps',type=int,choices=[4,8]);p.add_argument('--seed-count',type=int,default=32);p.add_argument('--sample-k',type=int,default=20);p.add_argument('--top-p',type=float,default=.95);p.add_argument('--temperature',type=float,default=.6)
    p.add_argument('--gpu-memory-utilization',type=float,default=float(os.getenv('GPU_MEMORY_UTILIZATION','.60')));p.add_argument('--kv-cache-memory-bytes',type=int,default=int(os.getenv('KV_CACHE_MEMORY_BYTES','4294967296')));p.add_argument('--linear-backend',choices=['marlin','humming'],default=os.getenv('LIGHTHEAD_LINEAR_BACKEND','marlin'))
    p.add_argument('--asset',type=Path,default=os.getenv('ASSET'));p.add_argument('--capture',type=Path,default=os.getenv('CAPTURE'));p.add_argument('--tuning-plan',type=Path);p.add_argument('--dispatch-plan',type=Path)
    p.add_argument('--holdout-batches',type=int,default=64);p.add_argument('--train-batches',type=int,default=24);p.add_argument('--iters',type=int,default=16);p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--seed',type=int,default=1270000);p.add_argument('--categorical-draws',type=int,default=64)
    p.add_argument('--flashsampling-repo',type=Path,default=Path(os.getenv('LIGHTHEAD_FLASHSAMPLING_REPO','third_party/FlashSampling')))
    p.add_argument('--assume-rn',action='store_true',default=rn_assumptions_accepted(legacy_truthy=True));p.add_argument('--resume',action='store_true',help='reuse only completed evaluation jobs with identical settings')
    return p


def selection(methods,target,suite):
    if 'all' in methods and len(methods)!=1:raise ValueError('all must be used alone')
    methods=list(TASKS) if methods==['all'] else list(dict.fromkeys(methods))
    if target!='head':raise ValueError('E2E evaluation uses scripts/benchmark_speed.py')
    jobs=[];skips=[]
    suites=list(TASKS['stock']) if suite in ('all','auto') else [suite]
    # Auto measures only tasks relevant to requested optimized methods (stock alone measures all).
    if suite=='auto' and any(x!='stock' for x in methods):suites=[s for s in suites if any(s in TASKS[x] for x in methods if x!='stock')]
    for s in suites:
        for method in methods:
            if s in TASKS[method]:jobs.append(('head',method,s))
            else:skips.append(dict(target='head',method=method,suite=s,reason='not implemented for this sampling task'))
    if not jobs:raise ValueError('no supported measurement; '+str(skips))
    return jobs,skips


def external_identity(path):
    return {'path':str(path.resolve()),'sha256':sha(path)} if path else None


def source_digest():
    root=Path(__file__).resolve().parent
    return hashlib.sha256(json.dumps({str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*')) if p.is_file() and p.suffix in ('.py','.cpp','.cu','.cuh','.h','.ptx') and 'research' not in p.relative_to(root).parts},sort_keys=True).encode()).hexdigest()


def main():
    p=parser();a=p.parse_args()
    if a.dispatch_search is None:a.dispatch_search=True
    try:jobs,skips=selection(a.method,a.target,a.suite)
    except ValueError as e:p.error(str(e))
    ms=sorted(set(a.batch_sizes));needs_lighthead=any(j[1]=='lighthead' for j in jobs)
    if not(ms and all(1<=m<=16 for m in ms) and 1<=a.sample_k<=a.seed_count<=256 and 0<a.top_p<=1 and a.temperature>0 and min(a.holdout_batches,a.train_batches,a.iters,a.rounds,a.categorical_draws)>0 and 0<a.gpu_memory_utilization<=1):p.error('invalid test parameters')
    if needs_lighthead and not a.assume_rn:p.error('Read the proof assumptions; use --assume-rn or USE_LIGHTHEAD=1')
    if a.tuning_plan and not a.humming_autotune:p.error('--tuning-plan requires --humming-autotune; default is OFF')
    if any(j[1]=='qrita' for j in jobs) and not 0<a.top_p<1:p.error('Qrita comparison requires active top-p')
    model=resolve_model(a.model,a.revision,local_only=enabled('LIGHTHEAD_HF_LOCAL_ONLY') or enabled('HF_HUB_OFFLINE'),refresh=enabled('LIGHTHEAD_HF_REFRESH'))
    root=Path(a.run_root or ('runs/'+''.join(c if c.isalnum() or c in '_.-' else '_' for c in a.model+'@'+a.revision)+'_evaluation')).resolve();root.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ);env.setdefault('CUDA_VISIBLE_DEVICES','0');env.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',VLLM_MARLIN_USE_ATOMIC_ADD='0');env.pop('VLLM_BATCH_INVARIANT',None)
    hw=json.loads(subprocess.check_output([sys.executable,'-m','lighthead.hardware','--tensor-parallel-size',str(a.tensor_parallel_size)]+(['--require-conditional'] if needs_lighthead else []),env=env,text=True));env['TORCH_CUDA_ARCH_LIST']=hw['architecture'];print('Model:',model,'GPU:',hw['name'],hw['architecture'],'Humming autotune:',a.humming_autotune,flush=True)
    if not hw['tested_family']:print('Warning: this GPU is not yet measured; native qualification and runtime checks remain required.',flush=True)
    if a.policy=='interval' and not a.assume_rn:p.error('interval policy requires RN assumptions')
    ctas=a.ctas or hw['refinement_ctas'];warps=a.warps or hw['refinement_warps'];variant=QuantizationOptions(a.quant_objective,a.activation_weighting,a.diagonal_scaling,a.base_bits).variant(a.residual_stages);pipeline='optimized' if a.fused_refinement else 'split';seed_backend='hierarchical' if a.hierarchical_seed else 'torch'
    gpu_id={k:hw[k] for k in ('name','capability','multiprocessors','total_memory','torch','cuda')}
    setup_id=dict(model=str(model),gpu=gpu_id,tensor_parallel_size=1,variant=variant,pipeline=pipeline,seed_backend=seed_backend,ctas=ctas,warps=warps,policy=a.policy,ms=ms,humming_autotune=a.humming_autotune,dispatch_search=a.dispatch_search,linear_backend=a.linear_backend,k=a.sample_k,p=a.top_p,temp=a.temperature,seed_count=a.seed_count,train_batches=a.train_batches,holdout_batches=a.holdout_batches,iters=a.iters,rounds=a.rounds,asset=external_identity(a.asset),capture=external_identity(a.capture/'manifest.json' if a.capture else None),tuning_plan=external_identity(a.tuning_plan),dispatch_plan=external_identity(a.dispatch_plan),source_sha=source_digest())
    def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()[:16]
    setup=root/'setup'/digest(setup_id);setup.mkdir(parents=True,exist_ok=True);write(setup/'settings.json',setup_id)
    asset=a.asset.resolve() if a.asset else setup/'asset.pt';cap=a.capture.resolve() if a.capture else setup/'capture';tune=a.tuning_plan.resolve() if a.tuning_plan else setup/'humming_tuning'/'tuning_plan.json';dispatch=a.dispatch_plan.resolve() if a.dispatch_plan else setup/'dispatch'/'dispatch_plan.json'
    rn=['--assume-native-rn','--assume-humming-rn'];common=['--model',model,'--asset',asset];shapes=['--batch-sizes',*ms];options=['--variant',variant,'--pipeline',pipeline,'--seed-backend',seed_backend,'--ctas',ctas,'--warps',warps,'--policy',a.policy,'--seed-count',a.seed_count,'--sample-k',a.sample_k,'--top-p',a.top_p,'--temperature',a.temperature];mem=['--gpu-memory-utilization',a.gpu_memory_utilization,'--kv-cache-memory-bytes',a.kv_cache_memory_bytes];sampling=['--sample-k',a.sample_k,'--top-p',a.top_p,'--temperature',a.temperature];search=['--train-batches',a.train_batches,'--holdout-batches',a.holdout_batches,'--iters',a.iters,'--rounds',a.rounds]
    def run(module,args):
        cmd=[sys.executable,'-u','-m',module,*map(str,args)];print('+',' '.join(cmd),flush=True);subprocess.run(cmd,env=env,check=True)
    def complete(path):
        try:return json.loads((path/'manifest.json').read_text()).get('complete') is True
        except (OSError,ValueError):return False
    def stage(folder,module,args):
        if folder.exists():
            if complete(folder):return
            raise RuntimeError(f'incomplete setup {folder}; move it aside before retrying')
        run(module,args+['--out',folder])
        if not complete(folder):raise RuntimeError(f'incomplete setup {folder}')
    if not asset.is_file():
        if a.asset:raise FileNotFoundError(asset)
        run('lighthead','prepare --model'.split()+[model,'--out',asset])
    if not complete(cap):
        if a.capture or cap.exists():raise RuntimeError(f'incomplete capture {cap}; provide a complete capture or move it aside')
        stage(cap,'lighthead',['capture','--model',model,'--tp',1,'--tokens',128,'--linear-backend',a.linear_backend,*sampling,*mem])
    tune_args=[]
    if needs_lighthead:
        if a.humming_autotune:
            if a.tuning_plan:
                if not tune.is_file():raise FileNotFoundError(tune)
            elif not tune.is_file():stage(tune.parent,'lighthead',['tune',*common,'--capture',cap,*shapes,*options,*search,*rn])
            tune_args=['--tuning-plan',tune]
        if a.dispatch_plan:
            if not dispatch.is_file():raise FileNotFoundError(dispatch)
        elif not dispatch.is_file():stage(dispatch.parent,'lighthead',['dispatch',*common,'--capture',cap,*shapes,*options,*search,*rn,*tune_args,'--dispatch-search' if a.dispatch_search else '--no-dispatch-search'])
    dispatch_args=['--dispatch-plan',dispatch] if needs_lighthead else []
    cfg=dict(setup=str(setup),target='head',metric=a.metric,jobs=jobs,skipped=skips,seed=a.seed,gpu_memory=a.gpu_memory_utilization,kv_bytes=a.kv_cache_memory_bytes,draws=a.categorical_draws,flashsampling_repo=str(a.flashsampling_repo.resolve()))
    dest=root/'evaluations'/digest(cfg);dest.mkdir(parents=True,exist_ok=True);manifest=dest/'manifest.json';write(manifest,dict(complete=False,**cfg));print('Run output:',dest,flush=True)
    for z in skips:print('NOT APPLICABLE:',z,flush=True)
    results=[];failures=[]
    def test(folder,module,args,**meta):
        try:
            if folder.exists():
                if not a.resume or not complete(folder):raise RuntimeError(f'existing result {folder}; use --resume for completed jobs or move incomplete directory aside')
            else:run(module,args+['--out',folder])
            if not complete(folder):raise RuntimeError('job did not complete')
            results.append(dict(path=str(folder),**meta));return True
        except (RuntimeError,subprocess.CalledProcessError) as exc:
            failures.append(dict(path=str(folder),error=str(exc),**meta));print('FAILED',failures[-1],flush=True);return False
        finally:write(manifest,dict(complete=False,**cfg,results=results,failures=failures))
    for target,method,suite in jobs:
        for m in ms:
            folder=dest/'head'/suite/method/f'm{m}'
            args=[*common,'--capture',cap,'--method',method,'--suite',suite,'--metric',a.metric,'--batch-size',m,'--holdout-batches',a.holdout_batches,'--iters',a.iters,'--rounds',a.rounds,'--seed',a.seed,'--categorical-draws',a.categorical_draws,'--flashsampling-repo',a.flashsampling_repo.resolve(),*sampling]
            if method=='lighthead':args+=dispatch_args+tune_args+rn
            test(folder,'lighthead.benchmarks.head_eval',args,target=target,method=method,suite=suite,m=m)
    write(manifest,dict(complete=not failures,**cfg,results=results,failures=failures));from lighthead.benchmarks.results import report;report(dest)
    if failures:raise SystemExit(1)

if __name__=='__main__':main()
