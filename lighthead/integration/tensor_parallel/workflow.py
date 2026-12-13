"""TP2 experiments use real rank-local projection and offline paired E2E waves."""
import hashlib,json,subprocess
from lighthead.utils.common import write
from lighthead.benchmarks.results import report


def evaluate_tp2(a,model,root,setup,setup_id,jobs,skips,env,run,complete,stage,ms,variant,ctas,warps,pipeline,seed_backend,needs_lighthead):
    assets=a.asset.resolve() if a.asset else setup/'rank_assets'
    if needs_lighthead and not complete(assets):
        if a.asset:raise RuntimeError('provide complete rank assets, not a TP1 asset')
        stage(assets,'lighthead.integration.tensor_parallel.prepare',['--model',model])
    staggered=a.tp_staggered or a.tp_strategy=='representative'
    settings=dict(max_model_len=a.max_model_len,adaptive_capacity=a.tp_adaptive_capacity,staggered=staggered,tensor_parallel_size=2,tp_strategy=a.tp_strategy,tp_wire_capacity=a.tp_wire_capacity,tp_profile=a.tp_profile,setup=str(setup),target='e2e',metric=a.metric,jobs=jobs,skipped=skips,waves=a.waves,input_len=a.input_len,output_len=a.output_len,seed=a.seed,random_input=a.random_input,gpu_memory=a.gpu_memory_utilization,kv_bytes=a.kv_cache_memory_bytes,harness='offline_llm_generate')
    dest=root/'evaluations'/hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()[:16];dest.mkdir(parents=True,exist_ok=True)
    results=[];failures=[]
    def save(done):write(dest/'manifest.json',dict(complete=done,**settings,results=results,failures=failures))
    save(False)
    for c in ms:
        folder=dest/'e2e'/f'live_c{c}'
        modes={'speed':'stock,speed','accuracy':'stock,audit','all':'stock,audit,speed'}[a.metric] if needs_lighthead else 'stock'
        # Validation evidence is keyed by the identical engine settings as well as rank, model, source, and hardware.
        contract=dict(max_model_len=a.max_model_len,adaptive_capacity=a.tp_adaptive_capacity,staggered=staggered,c=c,strategy=a.tp_strategy,wire_capacity=a.tp_wire_capacity,profile=a.tp_profile,input_len=a.input_len,output_len=a.output_len,gpu_memory=a.gpu_memory_utilization,kv_bytes=a.kv_cache_memory_bytes)
        key=hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()[:16]
        cache=setup/'native_validation_cache'/f'c{c}_{key}'
        args=['--model',model,'--out',folder,'--cache-dir',cache,'--concurrency',c,'--batch-sizes',*(range(1,c+1) if staggered else [c]),'--modes',modes,'--variant',variant,'--ctas',ctas,'--warps',warps,'--pipeline',pipeline,'--seed-backend',seed_backend,'--policy',a.policy,'--capacity',a.tp_capacity,'--strategy',a.tp_strategy,'--wire-capacity',a.tp_wire_capacity,'--sample-k',a.sample_k,'--seed-count',a.seed_count,'--top-p',a.top_p,'--temperature',a.temperature,'--waves',a.waves,'--input-len',a.input_len,'--output-len',a.output_len,'--seed',a.seed,'--linear-backend',a.linear_backend,'--gpu-memory-utilization',a.gpu_memory_utilization,'--kv-cache-memory-bytes',a.kv_cache_memory_bytes]
        if staggered:args+=['--staggered']
        if a.max_model_len is not None:args+=['--max-model-len',a.max_model_len]
        if a.tp_adaptive_capacity:args+=['--adaptive-capacity']
        if a.tp_profile:args+=['--profile']
        if needs_lighthead:args+=['--assets',assets,'--assume-native-rn','--assume-humming-rn']
        if a.random_input:args+=['--random-input']
        meta=dict(path=str(folder),target='e2e',method='lighthead' if needs_lighthead else 'stock',m=c,tp=2)
        try:
            if folder.exists():
                if not (a.resume and complete(folder)):raise RuntimeError(f'existing result {folder}; move incomplete directory aside or use --resume')
            else:run('lighthead.integration.tensor_parallel.e2e',args)
            if not complete(folder):raise RuntimeError('TP2 job did not complete')
            results.append(meta)
        except (RuntimeError,subprocess.CalledProcessError) as e:
            failures.append(dict(meta,error=str(e)));print('FAILED',failures[-1],flush=True)
            save(False);break
        save(False)
    save(not failures);report(dest)
    if failures:raise SystemExit(1)
