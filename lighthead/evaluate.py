"""Development workflow: independently select methods, measurement scope and metrics."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
from lighthead.benchmarks.head_eval import TASKS
from lighthead.utils.common import write,csvwrite,sha
from lighthead.data.model_cache import resolve_model,enabled
from lighthead.quantization.ablation import QuantizationOptions
from lighthead.integration.bootstrap import rn_assumptions_accepted
from lighthead.integration.tensor_parallel.strategies import STRATEGIES,DYNAMIC,GRAPH


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',nargs='?',default=os.getenv('MODEL_ID','JunHowie/Qwen3-8B-GPTQ-Int4'));p.add_argument('run_root',nargs='?',default=os.getenv('RUN_ROOT'))
    p.add_argument('--revision',default=os.getenv('MODEL_REVISION','main'));p.add_argument('--target',choices=['head','e2e','all'],default='e2e');p.add_argument('--metric',choices=['speed','accuracy','all'],default='all')
    p.add_argument('--method',nargs='+',choices=['stock','lighthead','qrita','flashsampling','all'],default=['lighthead','stock']);p.add_argument('--suite',choices=['auto','topk','greedy','filtered','categorical','all'],default='auto')
    p.add_argument('--tensor-parallel-size','--tp',type=int,choices=[1,2],default=int(os.getenv('TENSOR_PARALLEL_SIZE','1')));p.add_argument('--tp-capacity',type=int,default=1024);p.add_argument('--tp-wire-capacity',type=int,default=32);p.add_argument('--tp-strategy',choices=STRATEGIES,default='full_gather_graph');p.add_argument('--activation-weighting',action=argparse.BooleanOptionalAction,default=True);p.add_argument('--diagonal-scaling',action=argparse.BooleanOptionalAction,default=True);p.add_argument('--batch-sizes',type=int,nargs='+',default=[1,2,4,8,16]);p.add_argument('--humming-autotune',action=argparse.BooleanOptionalAction,default=enabled('LIGHTHEAD_HUMMING_AUTOTUNE'));p.add_argument('--dispatch-search',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--tp-profile',action='store_true',help='diagnostic GPU/host timings for composite graph and Stock; not throughput measurement');p.add_argument('--dynamic-m','--tp-staggered',dest='tp_staggered',action=argparse.BooleanOptionalAction,default=None,help='default: stagger request lengths and prepare exact M=1..C');p.add_argument('--fixed-m',dest='tp_staggered',action='store_false',default=None);p.add_argument('--e2e-harness',choices=['offline','http'],default=None);p.add_argument('--tp-adaptive-capacity',action=argparse.BooleanOptionalAction,default=None,help='use smaller per-M capacity for full/support gather graphs')
    p.add_argument('--base-bits',type=int,choices=range(3,8),default=5,help='base LM-head weight precision')
    p.add_argument('--quant-objective',choices=['l2','l3','l4','maxabs'],default='l3')
    p.add_argument('--residual-stages',type=int,choices=[2,3],default=3);p.add_argument('--fused-refinement',action=argparse.BooleanOptionalAction,default=True);p.add_argument('--hierarchical-seed',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--policy',choices=['qualified','interval'],default='qualified');p.add_argument('--ctas',type=int);p.add_argument('--warps',type=int,choices=[4,8]);p.add_argument('--seed-count',type=int,default=32);p.add_argument('--sample-k',type=int,default=20);p.add_argument('--top-p',type=float,default=.95);p.add_argument('--temperature',type=float,default=.6)
    p.add_argument('--gpu-memory-utilization',type=float,default=float(os.getenv('GPU_MEMORY_UTILIZATION','.60')));p.add_argument('--kv-cache-memory-bytes',type=int,default=int(os.getenv('KV_CACHE_MEMORY_BYTES','4294967296')));p.add_argument('--linear-backend',choices=['marlin','humming'],default=os.getenv('LIGHTHEAD_LINEAR_BACKEND','marlin'))
    p.add_argument('--asset',type=Path,default=os.getenv('ASSET'));p.add_argument('--capture',type=Path,default=os.getenv('CAPTURE'));p.add_argument('--tuning-plan',type=Path);p.add_argument('--dispatch-plan',type=Path)
    p.add_argument('--holdout-batches',type=int,default=64);p.add_argument('--train-batches',type=int,default=24);p.add_argument('--iters',type=int,default=16);p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--waves',type=int,default=4);p.add_argument('--input-len',type=int,default=128);p.add_argument('--output-len',type=int,default=512);p.add_argument('--max-model-len',type=int,help='override benchmark/server context limit; default max(1024,input+output+32)');p.add_argument('--seed',type=int,default=1270000);p.add_argument('--port',type=int,default=8000);p.add_argument('--categorical-draws',type=int,default=64)
    p.add_argument('--flashsampling-repo',type=Path,default=Path(os.getenv('LIGHTHEAD_FLASHSAMPLING_REPO','third_party/FlashSampling')));p.add_argument('--random-input',action='store_true',default=enabled('LIGHTHEAD_RANDOM_INPUT'))
    p.add_argument('--assume-rn',action='store_true',default=rn_assumptions_accepted(legacy_truthy=True));p.add_argument('--resume',action='store_true',help='reuse only completed evaluation jobs with identical settings');p.add_argument('--c1-trace-evidence',type=Path)
    return p


def selection(methods,target,suite):
    if 'all' in methods and len(methods)!=1:raise ValueError('all must be used alone')
    methods=list(TASKS) if methods==['all'] else list(dict.fromkeys(methods))
    targets=['head','e2e'] if target=='all' else [target];jobs=[];skips=[]
    if 'head' in targets:
        suites=list(TASKS['stock']) if suite in ('all','auto') else [suite]
        # Auto measures only tasks relevant to requested optimized methods (stock alone measures all).
        if suite=='auto' and any(x!='stock' for x in methods):suites=[s for s in suites if any(s in TASKS[x] for x in methods if x!='stock')]
        for s in suites:
            for method in methods:
                if s in TASKS[method]:jobs.append(('head',method,s))
                else:skips.append(dict(target='head',method=method,suite=s,reason='not implemented for this sampling task'))
    if 'e2e' in targets:
        for method in methods:
            if method=='flashsampling':skips.append(dict(target='e2e',method=method,reason='no compatible FlashSampling vLLM integration in this release'))
            else:jobs.append(('e2e',method,'filtered'))
    if not jobs:raise ValueError('no supported measurement; '+str(skips))
    return jobs,skips


def external_identity(path):
    return {'path':str(path.resolve()),'sha256':sha(path)} if path else None


def source_digest():
    root=Path(__file__).resolve().parent
    return hashlib.sha256(json.dumps({str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*')) if p.is_file() and p.suffix in ('.py','.cpp','.cu','.cuh','.h','.ptx') and 'research' not in p.relative_to(root).parts},sort_keys=True).encode()).hexdigest()


def e2e_modes(metric,lighthead):
    return {'all':'stock,audit,speed','accuracy':'stock,audit','speed':'stock,speed'}[metric] if lighthead else 'stock'


def main():
    p=parser();a=p.parse_args()
    if a.e2e_harness is None:a.e2e_harness='http' if a.c1_trace_evidence or 'qrita' in a.method or (a.method==['all'] and a.tensor_parallel_size==1) else 'offline'
    if a.tp_staggered is None:a.tp_staggered=(a.target!='head' and a.e2e_harness=='offline' and (a.tensor_parallel_size==1 or a.tp_strategy in DYNAMIC))
    if a.tp_adaptive_capacity is None:a.tp_adaptive_capacity=(a.tensor_parallel_size==2 and a.tp_staggered and a.tp_strategy in ('full_gather_graph','support_gather_graph'))
    if a.dispatch_search is None:a.dispatch_search=a.tensor_parallel_size==1
    if a.tensor_parallel_size==2:
        if a.target!='e2e':p.error('TP2 currently supports E2E evaluation only; use TP1 for standalone Head')
        if any(x not in ('stock','lighthead','all') for x in a.method):p.error('TP2 supports stock and lighthead only')
        if a.humming_autotune or a.dispatch_search or a.tuning_plan or a.dispatch_plan or a.capture or a.c1_trace_evidence:p.error('TP2 currently uses Humming heuristics and a shared fixed capacity; no TP1 capture/plans or trace evidence')
        if not 64<=a.tp_capacity<=2048:p.error('TP2 capacity must be 64..2048')
        if a.tp_strategy.startswith('support_gather') and not a.sample_k<=a.tp_wire_capacity<=a.tp_capacity:p.error('support wire capacity must be between sample-k and tp-capacity')
        if a.method==['all']:a.method=['stock','lighthead']
    try:jobs,skips=selection(a.method,a.target,a.suite)
    except ValueError as e:p.error(str(e))
    if a.tp_profile and (a.tensor_parallel_size!=2 or a.tp_strategy not in GRAPH):p.error('--tp-profile requires a TP2 composite graph strategy')
    if a.tp_staggered and a.tensor_parallel_size==2 and a.tp_strategy not in DYNAMIC:p.error('dynamic M requires a dynamic TP2 strategy')
    if a.tensor_parallel_size==2 and a.e2e_harness!='offline':p.error('TP2 requires offline harness')
    if a.tp_adaptive_capacity and (a.tensor_parallel_size!=2 or a.tp_strategy not in ('full_gather_graph','support_gather_graph')):p.error('adaptive capacity requires full/support gather graph TP2')
    if a.e2e_harness=='offline' and any(j[1]=='qrita' for j in jobs):p.error('Qrita requires --e2e-harness http')
    if a.tp_staggered and any(j[1]=='qrita' for j in jobs):p.error('Qrita comparison requires --fixed-m')
    ms=sorted(set(a.batch_sizes));needs_lighthead=any(j[1]=='lighthead' for j in jobs);needs_head=any(j[0]=='head' for j in jobs)
    if not(all(1<=m<=16 for m in ms) and 1<=a.sample_k<=a.seed_count<=256 and 0<a.top_p<=1 and a.temperature>0 and min(a.holdout_batches,a.train_batches,a.iters,a.rounds,a.waves,a.categorical_draws)>0 and a.output_len>=64 and a.input_len>=2 and 0<a.gpu_memory_utilization<=1):p.error('invalid test parameters')
    if a.max_model_len is not None and a.max_model_len<a.input_len+a.output_len:p.error('--max-model-len must cover input+output lengths')
    if needs_lighthead and not a.assume_rn:p.error('Read the proof assumptions; use --assume-rn or USE_LIGHTHEAD=1')
    if a.tuning_plan and not a.humming_autotune:p.error('--tuning-plan requires --humming-autotune; default is OFF')
    if any(j[1]=='qrita' for j in jobs) and not 0<a.top_p<1:p.error('Qrita comparison requires active top-p')
    model=resolve_model(a.model,a.revision,local_only=enabled('LIGHTHEAD_HF_LOCAL_ONLY') or enabled('HF_HUB_OFFLINE'),refresh=enabled('LIGHTHEAD_HF_REFRESH'))
    root=Path(a.run_root or ('runs/'+''.join(c if c.isalnum() or c in '_.-' else '_' for c in a.model+'@'+a.revision)+'_evaluation')).resolve();root.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ);env.pop("LIGHTHEAD_PLUGIN_CONFIG",None);env.setdefault('CUDA_VISIBLE_DEVICES',','.join(map(str,range(a.tensor_parallel_size))));env.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',VLLM_MARLIN_USE_ATOMIC_ADD='0');env.pop('VLLM_BATCH_INVARIANT',None)
    hw=json.loads(subprocess.check_output([sys.executable,'-m','lighthead.hardware','--tensor-parallel-size',str(a.tensor_parallel_size)]+(['--require-conditional'] if needs_lighthead else []),env=env,text=True));env['TORCH_CUDA_ARCH_LIST']=hw['architecture'];print('Model:',model,'GPU:',hw['name'],hw['architecture'],'Humming autotune:',a.humming_autotune,flush=True)
    if not hw['tested_family']:print('Warning: this GPU is not yet measured; native qualification and runtime checks remain required.',flush=True)
    if a.policy=='interval' and not a.assume_rn:p.error('interval policy requires RN assumptions')
    ctas=a.ctas or hw['refinement_ctas'];warps=a.warps or hw['refinement_warps'];variant=QuantizationOptions(a.quant_objective,a.activation_weighting,a.diagonal_scaling,a.base_bits).variant(a.residual_stages);pipeline='optimized' if a.fused_refinement else 'split';seed_backend='hierarchical' if a.hierarchical_seed else 'torch'
    gpu_id={k:hw[k] for k in ('name','capability','multiprocessors','total_memory','torch','cuda')}
    setup_id=dict(dynamic_m=a.tp_staggered,e2e_harness=a.e2e_harness,tp_adaptive_capacity=a.tp_adaptive_capacity,model=str(model),gpu=gpu_id,tensor_parallel_size=a.tensor_parallel_size,tp_capacity=a.tp_capacity if a.tensor_parallel_size==2 else None,tp_strategy=a.tp_strategy if a.tensor_parallel_size==2 else None,tp_wire_capacity=a.tp_wire_capacity if a.tensor_parallel_size==2 else None,tp_profile=a.tp_profile if a.tensor_parallel_size==2 else None,variant=variant,pipeline=pipeline,seed_backend=seed_backend,ctas=ctas,warps=warps,policy=a.policy,ms=ms,humming_autotune=a.humming_autotune,dispatch_search=a.dispatch_search,linear_backend=a.linear_backend,k=a.sample_k,p=a.top_p,temp=a.temperature,seed_count=a.seed_count,train_batches=a.train_batches,holdout_batches=a.holdout_batches,iters=a.iters,rounds=a.rounds,asset=external_identity(a.asset/'manifest.json' if a.asset and a.tensor_parallel_size==2 else a.asset),capture=external_identity(a.capture/'manifest.json' if a.capture else None),tuning_plan=external_identity(a.tuning_plan),dispatch_plan=external_identity(a.dispatch_plan),source_sha=source_digest())
    def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()[:16]
    setup=root/'setup'/digest(setup_id);setup.mkdir(parents=True,exist_ok=True);write(setup/'settings.json',setup_id)
    asset=a.asset.resolve() if a.asset else setup/'asset.pt';cap=a.capture.resolve() if a.capture else setup/'capture';tune=a.tuning_plan.resolve() if a.tuning_plan else setup/'humming_tuning'/'tuning_plan.json';dispatch=a.dispatch_plan.resolve() if a.dispatch_plan else setup/'dispatch'/'dispatch_plan.json'
    rn=['--assume-native-rn','--assume-humming-rn'];common=['--model',model,'--asset',asset];plan_ms=list(range(1,max(ms)+1)) if a.tp_staggered and a.tensor_parallel_size==1 else ms;shapes=['--batch-sizes',*plan_ms];options=['--variant',variant,'--pipeline',pipeline,'--seed-backend',seed_backend,'--ctas',ctas,'--warps',warps,'--policy',a.policy,'--seed-count',a.seed_count,'--sample-k',a.sample_k,'--top-p',a.top_p,'--temperature',a.temperature];mem=['--gpu-memory-utilization',a.gpu_memory_utilization,'--kv-cache-memory-bytes',a.kv_cache_memory_bytes];sampling=['--sample-k',a.sample_k,'--top-p',a.top_p,'--temperature',a.temperature];search=['--train-batches',a.train_batches,'--holdout-batches',a.holdout_batches,'--iters',a.iters,'--rounds',a.rounds]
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
    if a.tensor_parallel_size==2:
        from lighthead.integration.tensor_parallel.workflow import evaluate_tp2
        return evaluate_tp2(a,model,root,setup,setup_id,jobs,skips,env,run,complete,stage,ms,variant,ctas,warps,pipeline,seed_backend,needs_lighthead)
    if needs_head or needs_lighthead:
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
    cfg=dict(max_model_len=a.max_model_len,staggered=a.tp_staggered,harness=a.e2e_harness,setup=str(setup),target=a.target,metric=a.metric,jobs=jobs,skipped=skips,waves=a.waves,input_len=a.input_len,output_len=a.output_len,seed=a.seed,random_input=a.random_input,gpu_memory=a.gpu_memory_utilization,kv_bytes=a.kv_cache_memory_bytes,draws=a.categorical_draws,flashsampling_repo=str(a.flashsampling_repo.resolve()),c1_trace_evidence=str(a.c1_trace_evidence.resolve()) if a.c1_trace_evidence else None)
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
        if target!='head':continue
        for m in ms:
            folder=dest/'head'/suite/method/f'm{m}'
            args=[*common,'--capture',cap,'--method',method,'--suite',suite,'--metric',a.metric,'--batch-size',m,'--holdout-batches',a.holdout_batches,'--iters',a.iters,'--rounds',a.rounds,'--seed',a.seed,'--categorical-draws',a.categorical_draws,'--flashsampling-repo',a.flashsampling_repo.resolve(),*sampling]
            if method=='lighthead':args+=dispatch_args+tune_args+rn
            test(folder,'lighthead.benchmarks.head_eval',args,target=target,method=method,suite=suite,m=m)
    e2e_methods={j[1] for j in jobs if j[0]=='e2e'}
    for c in ms if e2e_methods else []:
        lh='lighthead' in e2e_methods
        modes=e2e_modes(a.metric,lh)
        folder=dest/'e2e'/f'live_c{c}'
        # Legacy is needed as a correctness/speed reference even if not explicitly selected.
        args=['benchmark',*common,'--modes',modes,'--cache-dir',setup/'native_validation_cache','--concurrency',c,'--batch-sizes',*(range(1,c+1) if a.tp_staggered else [c]),'--waves',a.waves,'--input-len',a.input_len,'--output-len',a.output_len,'--seed',a.seed,'--port',a.port,'--linear-backend',a.linear_backend,*options,*mem,*rn]
        if a.random_input:args+=['--random-input']
        if a.tp_staggered:args+=['--staggered']
        if a.max_model_len is not None:args+=['--max-model-len',a.max_model_len]
        if a.e2e_harness=='offline':args+=['--offline']
        if lh:args+=dispatch_args+tune_args
        if lh and a.c1_trace_evidence and c==1:args+=['--c1-trace-evidence',a.c1_trace_evidence.resolve()]
        ok=test(folder,'lighthead',args,target='e2e',method='lighthead' if lh else 'stock',m=c)
        if 'qrita' in e2e_methods and ok:test(dest/'e2e'/f'qrita_c{c}','lighthead.benchmarks.qrita.single',['--model',model,'--source',folder,'--metric',a.metric,'--port',a.port],target='e2e',method='qrita',m=c)
    write(manifest,dict(complete=not failures,**cfg,results=results,failures=failures));from lighthead.benchmarks.results import report;report(dest)
    if failures:raise SystemExit(1)

if __name__=='__main__':main()
