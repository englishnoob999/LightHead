"""Actual vLLM TP2 live benchmark, separate process for each Stock/Audit/Speed.
Offline LLM.generate waves; not the HTTP harness used for TP1.
"""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from lighthead.utils.common import write,csvwrite,quantile
from lighthead.native.precision.guard import fp32
from .contract import geometry,validate_evidence
from .strategies import STRATEGIES,GRAPH,SYNC,DYNAMIC
from .worker_rpc import EXTENSION_CLASS, flush_workers

def worker(config):
    cfg=json.loads(Path(config).read_text());root=Path(cfg['root']);a=cfg['bench']
    for key in list(os.environ):
        if key.startswith('HS') or key in ('VLLM_BATCH_INVARIANT','VLLM_USE_V2_MODEL_RUNNER','VLLM_HUMMING_INPUT_QUANT_CONFIG','LIGHTHEAD_RUNTIME_CONFIG','LIGHTHEAD_CAPTURE_DIR','LIGHTHEAD_TRACE_FILE','LIGHTHEAD_TP_CONFIG'):os.environ.pop(key,None)
    os.environ.update(LIGHTHEAD_TP_CONFIG=str(Path(config).resolve()),VLLM_PLUGINS='lighthead',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_USE_FLASHINFER_SAMPLER='0',LIGHTHEAD_FORCE_PYTORCH_SAMPLER='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',VLLM_MARLIN_USE_ATOMIC_ADD='0',VLLM_WORKER_MULTIPROC_METHOD='spawn')
    from vllm import LLM,SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    import torch
    if torch.cuda.device_count()!=2:raise RuntimeError('expose exactly two CUDA devices')
    from lighthead.integration.vllm.offline import engine_args
    kwargs=engine_args(a,2)
    fields=getattr(EngineArgs,'__dataclass_fields__',{})
    if 'worker_extension_cls' not in fields:raise RuntimeError('installed vLLM does not expose worker_extension_cls')
    kwargs['worker_extension_cls']=EXTENSION_CLASS
    if 'enable_batch_sharded_sampling' in fields:kwargs['enable_batch_sharded_sampling']=False
    else:raise RuntimeError('cannot explicitly disable batch-sharded sampling on installed EngineArgs')
    if 'enable_flashinfer_autotune' in fields:kwargs['enable_flashinfer_autotune']=False
    elif 'disable_flashinfer_autotune' in fields:kwargs['disable_flashinfer_autotune']=True
    if a['eager']:kwargs.pop('compilation_config');kwargs['enforce_eager']=True
    write(root/'engine_args.json',kwargs);llm=LLM(**kwargs)
    for r in range(2):
        d=json.loads((root/f'rank{r}.json').read_text());assert d['meta']['ready'] and d['mode']==cfg['mode']
    def flush(reset=False):
        # Only string method names + bool arguments cross the EngineCore IPC.
        # Do not enable pickle-based/insecure serialization for diagnostics.
        return flush_workers(llm,cfg['mode'],reset)
    flush() # preflight RPC outside timing
    from .representative import lengths_for_wave
    bank=json.loads(Path(a['workload']).read_text())['prompts'];rows=[];tokens=[]
    for wave in range(a['waves']+1):
        count=a['concurrency'];length=a['warmup'] if wave==0 else a['output_len'];start=wave*count
        lengths=lengths_for_wave(count,length) if cfg.get('staggered',cfg.get('strategy')=='representative') else [length]*count
        prompts=bank[start:start+count];params=[SamplingParams(n=1,temperature=a['temperature'],top_k=a['sample_k'],top_p=a['top_p'],min_p=0.,repetition_penalty=1.,frequency_penalty=0.,presence_penalty=0.,seed=a['seed']+start+j,max_tokens=lengths[j],ignore_eos=True,skip_special_tokens=False) for j in range(count)]
        t=time.perf_counter();out=llm.generate([dict(prompt_token_ids=x) for x in prompts],params,use_tqdm=False);elapsed=time.perf_counter()-t
        if len(out)!=count or any(len(o.outputs)!=1 or len(o.outputs[0].token_ids)!=expected or list(o.prompt_token_ids)!=x for o,x,expected in zip(out,prompts,lengths)):raise RuntimeError('request alignment/length mismatch')
        if wave==0:
            flush(reset=True);continue
        flush() # elapsed time already recorded; both workers are idle
        tokens.extend([list(o.outputs[0].token_ids) for o in out]);rows.append(dict(wave=wave,tokens=sum(lengths),seconds=elapsed,tok_s=sum(lengths)/elapsed));csvwrite(root/'waves.csv',rows);write(root/'tokens.json',tokens)
        print('[LightHead TP2]',cfg['mode'],'wave',wave,'tok/s',rows[-1]['tok_s'],flush=True)
    # Worker diagnostics are flushed after every timed wave, and reset after warmup.
    write(root/'result.json',dict(complete=True,tokens=sum(x['tokens'] for x in rows),seconds=sum(x['seconds'] for x in rows),tok_s=sum(x['tokens'] for x in rows)/sum(x['seconds'] for x in rows)))

def main():
    if len(sys.argv)==3 and sys.argv[1]=='--worker':return worker(sys.argv[2])
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--assets',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--concurrency',type=int,choices=range(1,17),required=True);p.add_argument('--batch-sizes',nargs='+',type=int);p.add_argument('--staggered',action='store_true');p.add_argument('--waves',type=int,default=4);p.add_argument('--input-len',type=int,default=128);p.add_argument('--output-len',type=int,default=512);p.add_argument('--max-model-len',type=int);p.add_argument('--warmup',type=int,default=64);p.add_argument('--seed',type=int,default=1270000);p.add_argument('--sample-k',type=int,default=20);p.add_argument('--temperature',type=float,default=.6);p.add_argument('--top-p',type=float,default=.95);p.add_argument('--seed-count',type=int,default=32);p.add_argument('--capacity',type=int,default=1024);p.add_argument('--adaptive-capacity',action='store_true');p.add_argument('--wire-capacity',type=int,default=32);p.add_argument('--profile',action='store_true');p.add_argument('--strategy',choices=STRATEGIES,default='single_gather');p.add_argument('--tuning-plan',type=Path);p.add_argument('--probes',type=int,default=8);p.add_argument('--workspace-mib',type=int,default=4);p.add_argument('--full-algos',type=int,default=32);p.add_argument('--variant',default='progressive_int5');p.add_argument('--policy',choices=['qualified','interval'],default='qualified');p.add_argument('--min-audit-batches',type=int,default=16);p.add_argument('--gpu-memory-utilization',type=float,default=.75);p.add_argument('--kv-cache-memory-bytes',type=int,default=4294967296);p.add_argument('--prompts',type=Path);p.add_argument('--random-input',action='store_true');p.add_argument('--eager',action='store_true');p.add_argument('--modes',choices=['stock','stock,audit','stock,audit,speed','stock,speed'],default='stock,audit,speed');p.add_argument('--cache-dir',type=Path);p.add_argument('--linear-backend',choices=['marlin','humming'],default='marlin');p.add_argument('--ctas',type=int,default=512);p.add_argument('--warps',type=int,choices=[4,8],default=4);p.add_argument('--pipeline',choices=['optimized','split'],default='optimized');p.add_argument('--seed-backend',choices=['hierarchical','torch'],default='hierarchical');p.add_argument('--assume-native-rn',action='store_true');p.add_argument('--assume-humming-rn',action='store_true');a=p.parse_args()
    if a.max_model_len is not None and a.max_model_len<a.input_len+max(a.output_len,a.warmup):p.error('context limit too small')
    if a.modes!='stock' and not(a.assume_native_rn and a.assume_humming_rn):p.error('explicit RN assumptions required; see PROOF.md')
    if not(1<=a.sample_k<=a.seed_count<=256 and a.sample_k<=a.capacity<=2048 and .1<=a.temperature<=2 and 0<a.top_p<=1 and min(a.waves,a.input_len,a.output_len,a.warmup,a.probes,a.min_audit_batches)>0):p.error('invalid options')
    a.tuning_plan=a.tuning_plan.resolve() if a.tuning_plan else None;a.model=a.model.resolve();a.assets=a.assets.resolve() if a.assets else None;a.out=a.out.resolve();a.staggered=a.staggered or a.strategy=='representative';ms=sorted(set(a.batch_sizes or (range(1,a.concurrency+1) if a.staggered else [a.concurrency])));
    if any(m<1 or m>a.concurrency for m in ms):p.error('invalid shape list')
    if a.staggered and (a.strategy not in DYNAMIC or ms!=list(range(1,a.concurrency+1))):p.error('staggered workload requires a dynamic strategy and every exact M=1..concurrency')
    if a.strategy=='single_gather_graph' and ms!=[a.concurrency]:p.error('single_gather_graph requires one fixed M per worker; use evaluate --batch-sizes to sweep')
    if a.adaptive_capacity and a.strategy not in ('full_gather_graph','support_gather_graph'):p.error('adaptive capacity requires full/support gather graph')
    if a.profile and a.strategy not in GRAPH:p.error('profile requires a composite graph strategy')
    if a.strategy.startswith('support_gather') and not a.sample_k<=a.wire_capacity<=a.capacity:p.error('invalid support wire capacity')
    from lighthead.integration.vllm.contract import preflight
    from lighthead.integration.vllm.workload import bank_tokens
    c=preflight(a.model);geometry(c)
    if a.modes!='stock' and (a.assets is None or not (a.assets/'manifest.json').is_file()):p.error('TP2 rank assets required')
    if a.tuning_plan:p.error('TP2 tuning plan search is not integrated; use Humming default heuristic')
    if a.ctas<1:p.error('ctas must be positive')
    a.out.mkdir(parents=True,exist_ok=False);evidence=(a.cache_dir or a.out/'evidence').resolve();evidence.mkdir(parents=True,exist_ok=True)
    if a.modes=='stock,speed' and not all((evidence/f'rank{i}.json').is_file() for i in range(2)):raise RuntimeError('TP2 accuracy validation required before speed-only evaluation')
    if 'audit' in a.modes:
        for f in evidence.glob('rank*.json'):f.unlink()
    bank=bank_tokens(a,c,(a.waves+1)*a.concurrency);workload=a.out/'workload.json';write(workload,dict(prompts=bank,seed=a.seed));
    bench={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()};bench['workload']=str(workload)
    common=dict(adaptive_capacity=a.adaptive_capacity,staggered=a.staggered,strategy=a.strategy,wire_capacity=a.wire_capacity,profile=a.profile,ctas=a.ctas,warps=a.warps,pipeline=a.pipeline,seed_backend=a.seed_backend,tuning_plan=str(a.tuning_plan) if a.tuning_plan else None,assets=str(a.assets),evidence=str(evidence),batch_sizes=ms,variant=a.variant,policy=a.policy,seed_count=a.seed_count,capacity=a.capacity,probes=a.probes,workspace_mib=a.workspace_mib,full_algos=a.full_algos,min_audit_batches=a.min_audit_batches,sampler=dict(k=a.sample_k,p=fp32(a.top_p),temperature=fp32(a.temperature)),assume_native_rn=True,assume_humming_rn=True,bench=bench)
    man=dict(complete=False,settings=common,rows=[]);write(a.out/'manifest.json',man);base=None
    for mode in a.modes.split(','):
        root=a.out/mode;root.mkdir();cfg=root/'config.json';write(cfg,dict(common,root=str(root),mode=mode));
        try:
            with (root/'worker.log').open('w') as log:
                subprocess.run([sys.executable,'-u','-m','lighthead.integration.tensor_parallel.e2e','--worker',str(cfg)],stdout=log,stderr=subprocess.STDOUT,check=True)
        except subprocess.CalledProcessError:
            if mode!='stock':
                for f in evidence.glob('rank*.json'):f.unlink()
            raise RuntimeError(f'TP2 {mode} failed; see {root / "worker.log"}')
        r=json.loads((root/'result.json').read_text());ids=json.loads((root/'tokens.json').read_text());rank=[json.loads((root/f'rank{i}.json').read_text()) for i in range(2)];
        if not r['complete'] or any(not d['meta']['ready'] or d['mode']!=mode or d['meta'].get('diagnostic_scope')!='timed_waves' for d in rank):raise RuntimeError('incomplete run or missing timed-wave snapshot')
        if base is None:base=ids
        bad=sum(d['bad'] for d in rank);exact=sum(x==y for x,y in zip(ids,base));row=dict(mode=mode,staggered=a.staggered,strategy=a.strategy,tok_s=r['tok_s'],harness='offline_llm_generate',speedup=r['tok_s']/(man['rows'][0]['tok_s'] if man['rows'] else r['tok_s']),audit_bad=bad,exact_sequences=exact,total_sequences=len(ids),rank0_attempted=rank[0]['counts'].get('attempted',0),rank1_attempted=rank[1]['counts'].get('attempted',0),global_fast=sum(x.get('global_fast',0) for x in rank[0]['shapes'].values()),both_sparse_global_fast=sum(x.get('both_sparse_global_fast',0) for x in rank[0]['shapes'].values()),global_fallback=sum(x.get('global_fallback',0) for x in rank[0]['shapes'].values()),compact_certified=sum(x.get('compact_certified',0) for x in rank[0]['shapes'].values()),candidate_native=sum(x.get('candidate_native',0) for x in rank[0]['shapes'].values()))
        # Logical receive tensor sizes, not measured PCIe/NVLink traffic.
        row['gather_bytes_per_step']=rank[0]['meta'].get('packet_bytes',rank[0]['meta'].get('approximate_gather_bytes',{})).get(str(a.concurrency),0)
        if a.strategy in SYNC and mode!='stock':
            row.update(normal_head_collectives=1,normal_host_decisions=1,rank0_wire_collectives=rank[0]['counts'].get('wire_collectives',0),rank1_wire_collectives=rank[1]['counts'].get('wire_collectives',0),rank0_host_decisions=rank[0]['counts'].get('host_decisions',0),rank1_host_decisions=rank[1]['counts'].get('host_decisions',0))
        if a.strategy=='representative' and mode!='stock':
            row.update(normal_head_collectives=2,normal_host_decisions=1,rank0_wire_collectives=rank[0]['counts'].get('wire_collectives',0),rank1_wire_collectives=rank[1]['counts'].get('wire_collectives',0),rank0_host_decisions=rank[0]['counts'].get('host_decisions',0),rank1_host_decisions=rank[1]['counts'].get('host_decisions',0),remote_gather_bytes=rank[0]['meta']['remote_gather_bytes'],broadcast_bytes=rank[0]['meta']['broadcast_bytes'],rank0_representative_samples=rank[0]['counts'].get('representative_samples',0),rank1_representative_samples=rank[1]['counts'].get('representative_samples',0),observed_m=','.join(str(m) for m in ms if rank[0]['shapes'][str(m)].get('global_fast',0)>0))
            if rank[0]['meta']['sampler_graphs']!=ms or rank[1]['meta']['sampler_graphs'] or any(d['meta']['local_graphs']!=ms for d in rank):raise RuntimeError('representative graph placement mismatch')
        if a.strategy in GRAPH and mode!='stock':
            row.update(normal_head_graph_replays=1,rank0_head_graph_replays=rank[0]['counts'].get('head_graph_replays',0),rank1_head_graph_replays=rank[1]['counts'].get('head_graph_replays',0))
            if not all(d['meta'].get('collective_graph_captured') and d['counts'].get('head_graph_replays',0)>0 and d['meta'].get('collective_graph_shapes')==ms for d in rank):raise RuntimeError('captured TP2 head graph not observed')
        row['local_wire_rejected_after_rescore_rows']=sum(x.get('local_wire_rejected_after_rescore_rows',0) for d in rank for x in d['shapes'].values())
        row['diagnostic_scope']='timed_waves'
        row['matching_token_positions']=sum(x==y for u,v in zip(ids,base) for x,y in zip(u,v));row['total_tokens']=sum(map(len,ids));row['validated_rank_steps']=row['rank0_attempted'] if mode=='audit' else 0
        man['rows'].append(row);csvwrite(a.out/'comparison.csv',man['rows']);write(a.out/'manifest.json',man);print(row,flush=True)
        if mode!='stock' and a.concurrency==1 and ids!=base:
            for f in evidence.glob('rank*.json'):f.unlink()
            raise RuntimeError('C1 sequence mismatch; speed evidence revoked')
        if mode=='audit':
            if bad or rank[0]['counts'].get('attempted',0)!=rank[1]['counts'].get('attempted',0):raise RuntimeError('audit failure/rank coverage mismatch')
            for d in rank:
                d['complete']=True;validate_evidence(d,d['key'],ms,a.min_audit_batches)
            for i,d in enumerate(rank):write(evidence/f'rank{i}.json',d)
        if mode=='speed' and (bad or min(row['rank0_attempted'],row['rank1_attempted'],row['both_sparse_global_fast'],row['compact_certified'])<=0 or any(sum(z.get('sparse',0) for z in d['shapes'].values())<=0 for d in rank)):
            for f in evidence.glob('rank*.json'):f.unlink()
            raise RuntimeError('speed fast path not observed; evidence revoked')
    man['complete']=True;write(a.out/'manifest.json',man)
if __name__=='__main__':main()
