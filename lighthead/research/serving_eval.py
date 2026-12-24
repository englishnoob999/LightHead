"""Development-only evaluation of the public plugin, without E2E audit as a prerequisite.
Stock uses the same PyTorch sampler and precision contract but no LightHead head.
One timed E2E generation per mode supplies both throughput and token/text equality.
Separate same-state and traced diagnostics are never timed.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from lighthead.utils.common import write,csvwrite
from lighthead.integration.bootstrap import rn_assumptions_accepted
from lighthead.integration.defaults import BASE_BITS,REFINEMENTS,TP1_RESCORE_MODES,TP2_QUERY_MODES,tp2_query_defaults,validate_tp1_rescore,resolve_dtype,benchmark_multiprocessing_override,BENCHMARK_MP_ENV,BENCHMARK_MP_HELP


def compare(reference,actual):
    if not isinstance(reference,list) or not isinstance(actual,list):raise ValueError('token sequence lists required')
    if any(not isinstance(row,list) or any(type(x) is not int for x in row) for bank in (reference,actual) for row in bank):raise ValueError('invalid token IDs')
    from itertools import zip_longest
    exact=matched=total=0;diffs=[]
    for i,(a,b) in enumerate(zip_longest(reference,actual,fillvalue=None)):
        if a is not None and b is not None and a==b:exact+=1
        aa=a or [];bb=b or [];total+=max(len(aa),len(bb));matched+=sum(x==y for x,y in zip(aa,bb))
        if a!=b:
            first=next((j for j,(x,y) in enumerate(zip(aa,bb)) if x!=y),min(len(aa),len(bb)))
            diffs.append(dict(sequence=i,first_diff=first,stock_len=len(aa),actual_len=len(bb),stock_token=aa[first] if first<len(aa) else None,actual_token=bb[first] if first<len(bb) else None))
    return dict(exact_sequences=exact,total_sequences=max(len(reference),len(actual)),matching_token_positions=matched,total_tokens=total,exact=reference==actual,first_differences=diffs)


def worker(config):
    cfg=json.loads(Path(config).read_text());a=cfg['settings'];root=Path(cfg['root']);mode=cfg['mode'];tp=a['tp']
    if mode=='qrita':
        from .qrita_offline import worker as qrita_worker
        return qrita_worker(cfg)
    from lighthead.integration.shape_policy import execution_mode,padding_enabled
    head_mode=execution_mode(a.get('lighthead_mode') or os.getenv('LIGHTHEAD_MODE'))
    if a.get('audit_head'):head_mode='strict'
    if tp>1 and head_mode=='strict':raise ValueError('strict LightHead acceleration requires --tp 1; use stock for strict TP>=2')
    cases=cfg.get('cases')
    if cases is not None and (not cases or not (cfg.get('verification') or cfg.get('timed_benchmark')) or cfg.get('trace')):
        raise ValueError('engine reuse requires non-traced evaluation cases')
    for k in list(os.environ):
        if k.startswith(('LIGHTHEAD_','HS')) or k in ('VLLM_BATCH_INVARIANT','VLLM_USE_V2_MODEL_RUNNER','VLLM_HUMMING_INPUT_QUANT_CONFIG'):
            if k not in ('LIGHTHEAD_CACHE_DIR',):os.environ.pop(k,None)
    from lighthead.integration.public_runtime import VERIFICATION_ENV
    os.environ.update(VERIFICATION_ENV, LIGHTHEAD_ROW_FALLBACK='0',LIGHTHEAD_MODE=head_mode)
    os.environ.update(VLLM_PLUGINS='lighthead',LIGHTHEAD_ENABLED='1',USE_LIGHTHEAD='1',LIGHTHEAD_DEV_DIAGNOSTICS_DIR=str(root),LIGHTHEAD_DEV_REFERENCE='1' if mode=='stock' else '0',LIGHTHEAD_MAX_M=str(a['max_m']),LIGHTHEAD_TOP_K=str(a['sample_k']),LIGHTHEAD_SEED_COUNT=str(a['seed_count']),LIGHTHEAD_TOP_P=str(a['top_p']),LIGHTHEAD_TEMPERATURE=str(a['temperature']),VLLM_WORKER_MULTIPROC_METHOD='spawn',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    if cfg.get('batch_invariant') or a.get('rescore_backend','lt') not in (None,'lt') or a.get('benchmark_mode','speed')!='speed':
        raise ValueError('source uses a removed diagnostic; run a new benchmark')
    split_bits=a.get('split_int8_high_bits')
    split_mode=a.get('split_int8_mode','split')
    split_tile=a.get('split_int8_tile',32)
    from lighthead.core.metadata.split_variant import head_variant,validate_variant_dtype
    progressive_bits=a.get('progressive_base_bits',5)
    refinements=a.get('progressive_refinements',3)
    expected_variant=head_variant(tp,progressive_bits,split_bits,split_mode,split_tile,refinements=refinements)
    validate_variant_dtype(tp,a.get('dtype','half'),split_bits)
    os.environ['LIGHTHEAD_PROGRESSIVE_BASE_BITS']=str(progressive_bits)
    os.environ['LIGHTHEAD_PROGRESSIVE_REFINEMENTS']=str(refinements)
    tp1_rescore=validate_tp1_rescore(a.get('tp1_rescore_mode','native'),tp=tp,
        performance=head_mode=='performance',split_bits=split_bits,dtype=a.get('dtype'))
    if tp1_rescore=='direct_fused' and a.get('tp1_candidate_oracle'):
        raise ValueError('TP1 candidate oracle requires native union rescore')
    os.environ['LIGHTHEAD_TP1_RESCORE_MODE']=tp1_rescore
    os.environ['LIGHTHEAD_SEED_MODE']=a.get('seed_mode','native')
    if split_bits is not None:
        os.environ.update(LIGHTHEAD_SPLIT_INT8_HIGH_BITS=str(split_bits),LIGHTHEAD_SPLIT_INT8_MODE=split_mode,LIGHTHEAD_SPLIT_INT8_TILE=str(split_tile))
    workspace=a.get('workspace','private')
    if workspace not in ('private','shared'):raise ValueError('invalid workspace mode')
    os.environ['LIGHTHEAD_SHARE_WORKSPACE']='1' if workspace=='shared' else '0'
    from lighthead.native.lt_backend.workspace import resolve_graph_memory
    graph_memory=resolve_graph_memory(a.get('graph_memory'),tp,head_mode)
    os.environ['LIGHTHEAD_GRAPH_MEMORY']=graph_memory
    os.environ['LIGHTHEAD_MIXED_PREFILL']='1' if a.get('mixed_prefill',True) else '0'
    os.environ['LIGHTHEAD_SKIP_PADDING_ROWS']='1' if a.get('skip_padding_rows',True) else '0'
    os.environ['LIGHTHEAD_TP1_QUERY_RESCUE']='1' if a.get('tp1_query_rescue',True) else '0'
    os.environ['LIGHTHEAD_TP1_PRUNE_BOUNDS']='1' if a.get('tp1_prune_bounds',True) else '0'
    backend='lt'
    if a.get('dtype','half')=='bfloat16':
        if (a['tp']==2 and (not a.get('tp2_query_fallback') or a.get('tp2_seed_mode','native')!='native')) or not 2.**-20<=a['temperature']<=2.**20:raise ValueError('experimental BF16 requires Lt, bounded temperature and (for TP2) query fallback with native seed')
        os.environ['LIGHTHEAD_EXPERIMENTAL_BF16']='1'
    from lighthead.integration.shape_policy import shapes
    selected=shapes(min(a['max_m'],a['concurrency']),a.get('head_shapes'),padding=padding_enabled(head_mode,tp))
    os.environ['LIGHTHEAD_BATCH_SIZES']=','.join(map(str,selected))
    full_audit=bool(a.get('audit_head',False))
    if full_audit:
        if tp!=1 or mode!='speed' or not cfg.get('trace') or not cfg.get('shadow') or cfg.get('timed_benchmark'):
            raise ValueError('full head audit requires untimed TP1 same-state trace')
        os.environ['LIGHTHEAD_DEV_FULL_AUDIT']='1'
    startup_diag=bool(a.get('startup_diagnostics'))
    if startup_diag:
        if tp!=2 or not cfg.get('timed_benchmark') or cfg.get('trace') or a.get('tp_profile'):
            raise ValueError('startup diagnostics require ordinary TP2 benchmark without --tp-profile')
        os.environ['LIGHTHEAD_DEV_STARTUP_DIAGNOSTICS']='1'
        if a.get('native_cache_dir'):
            os.environ['LIGHTHEAD_DEV_NATIVE_CACHE_DIR']=a['native_cache_dir']
    if a.get('tp_profile'):
        if full_audit or cfg.get('trace') or cfg.get('verification'):raise ValueError('timed profiling cannot be combined with accuracy traces')
        os.environ['LIGHTHEAD_DEV_TP_PROFILE']='1'
    if a.get('tp1_candidate_oracle'):
        if tp!=1 or not a.get('tp_profile'):raise ValueError('candidate oracle requires TP1 --tp-profile')
        os.environ['LIGHTHEAD_DEV_TP1_CANDIDATE_ORACLE']='1'
    if tp==2:
        os.environ['LIGHTHEAD_TP2_CAPACITY_POLICY']=a.get('tp2_capacity_policy','reference')
        os.environ['LIGHTHEAD_TP2_CAPACITY']=str(a.get('tp2_capacity',0))
        if a.get('tp2_assets'):os.environ['LIGHTHEAD_DEV_TP2_ASSETS']=a['tp2_assets']
        os.environ['LIGHTHEAD_TP2_QUERY_FALLBACK']='1' if a.get('tp2_query_fallback') else '0'
        if a.get('tp2_query_fallback'):
            _,query_mode=tp2_query_defaults(tp,fallback=True,mode=a.get('tp2_query_mode'),
                diagnostic=True,seed_mode=a.get('tp2_seed_mode','native'))
            os.environ['LIGHTHEAD_TP2_QUERY_MODE']=query_mode
            os.environ['LIGHTHEAD_TP2_SEED_MODE']=a.get('tp2_seed_mode','native')
        if a.get('tp2_query_shadow'):
            if not cfg.get('verification') or cfg.get('timed_benchmark') or cfg.get('trace') or mode!='speed' or not a.get('tp2_query_fallback') or a.get('tp_profile'):
                raise ValueError('TP2 query shadow must be an untimed speed verification worker')
            os.environ['LIGHTHEAD_DEV_TP2_QUERY_SHADOW']='1'
    highm=a.get('verify_highm')
    if a.get('verify_serving_optimizations') or highm:
        if tp!=1 or mode!='speed' or head_mode!='performance' or a.get('dtype')!='half' or full_audit or not cfg.get('trace') or not cfg.get('shadow'):
            raise ValueError('serving optimization verification requires TP1 FP16 performance same-state shadow')
        os.environ.update(LIGHTHEAD_DEV_VERIFY_DYNAMIC='1',
                          LIGHTHEAD_INITIAL_TOKEN_EARLY_EXIT='1',LIGHTHEAD_INITIAL_TOKEN_TILE='256')
        if highm:
            # Isolate the new optimization from unproven seed tiling and
            # sampler-skip changes in both serving and diagnostic runs.
            os.environ.update(LIGHTHEAD_DIRECTED_SEED_TILE='1',LIGHTHEAD_DIRECT_SKIP_COMPACT_SAMPLER='0',
                              LIGHTHEAD_REFINE_BALANCE='1' if highm in ('balance','both') else '0',
                              LIGHTHEAD_INITIAL_TOKEN_MID_EXIT='1' if highm in ('mid','both') else '0')
        else:
            os.environ.update(LIGHTHEAD_DIRECTED_SEED_TILE='auto',LIGHTHEAD_DIRECT_SKIP_COMPACT_SAMPLER='1')
    from lighthead.integration.runtime_compat import REFERENCE_EXTENSION,reference_only_run,reference_diagnostics
    reference_only=reference_only_run(cfg,head_mode)
    if reference_only:os.environ['LIGHTHEAD_DEV_REFERENCE_ONLY']='1'
    from vllm import LLM,SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    import torch
    if torch.cuda.device_count()!=tp:raise RuntimeError(f'TP={tp} requires exactly {tp} visible CUDA devices, found {torch.cuda.device_count()}; CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")!r}. Set CUDA_VISIBLE_DEVICES to {tp} available GPU IDs or change --tp.')
    from lighthead.integration.vllm.offline import engine_args,lengths,EXTENSION_CLASS as tp1_extension
    from lighthead.integration.tensor_parallel.worker_rpc import EXTENSION_CLASS as tp2_extension,flush_workers
    kw=engine_args(a,tp);fields=EngineArgs.__dataclass_fields__
    if 'language_model_only' not in fields:kw.pop('language_model_only',None)
    if 'worker_extension_cls' not in fields:raise RuntimeError('vLLM EngineArgs missing worker_extension_cls')
    kw['worker_extension_cls']=REFERENCE_EXTENSION if reference_only else tp1_extension if tp==1 else tp2_extension
    if 'enable_batch_sharded_sampling' in fields:kw['enable_batch_sharded_sampling']=False
    if 'enable_flashinfer_autotune' in fields:kw['enable_flashinfer_autotune']=False
    elif 'disable_flashinfer_autotune' in fields:kw['disable_flashinfer_autotune']=True
    if cfg.get('trace'):
        from lighthead.research.divergence import EXTENSION_CLASS
        kw['worker_extension_cls']=EXTENSION_CLASS
    def progress(msg):
        if cfg.get('show_progress'):print(f'[generation stage] {mode}: {msg}',flush=True)
    progress('Initializing vLLM engine (model loading and qualification)')
    if cfg.get('stream') and not cfg.get('verification'):raise RuntimeError('streaming is restricted to E2E verification')
    if startup_diag:
        from lighthead.integration.startup_diagnostics import phase
        phase(root,'engine_start',mode=mode)
    write(root/'engine_args.json',kw);llm=LLM(**kw)
    if startup_diag:phase(root,'engine_ready',mode=mode)
    progress('Engine ready; reading diagnostics')
    initial_precision=None
    def flush(reset=False):
        nonlocal initial_precision
        flush.index+=1
        if reference_only:
            d=reference_diagnostics(tp,head_mode,graph_memory)
        elif tp==1:
            r=llm.collective_rpc('lighthead_tp1_flush_diagnostics',timeout=120,args=(reset,))
            if len(r)!=1 or r[0].get('mode')!=mode:raise RuntimeError(f'wrong TP1 mode: {r}')
            d=json.loads((root/'runtime_diagnostics.json').read_text())
        else:
            flush_workers(llm,mode,reset)
            d=[json.loads((root/f'rank{r}.json').read_text()) for r in range(tp)]
        ranks=[d['loaded']['lighthead_runtime']] if tp==1 else [r['meta'] for r in d]
        if all(meta.get('ready') for meta in ranks):
            contracts=llm.collective_rpc('lighthead_reference_precision',timeout=120)
            check_reference_precision(contracts,tp)
            if initial_precision is None:
                initial_precision=contracts
            elif contracts!=initial_precision:
                raise RuntimeError('Native reference precision changed during generation')
            for meta,contract in zip(ranks,contracts):
                meta['reference_precision']=contract
        return d
    flush.index=-1
    def meta(d):return d['loaded']['lighthead_runtime'] if tp==1 else d[0]['meta']
    d=flush();z=meta(d)
    if not z.get('ready') or z.get('mode')!=mode:
        raise RuntimeError('requested plugin path is not ready: '+str(z.get('startup_rejection','inspect worker.log')))
    if cfg.get('verification') or cfg.get('timed_benchmark'):
        expected_reference='pytorch_native'
        if any(q.get('reference')!=expected_reference or q.get('mode')!=mode or not q.get('ready') for q in ([z] if tp==1 else [r['meta'] for r in d])):
            raise RuntimeError('requested Head reference/mode not confirmed on every rank')
    if not reference_only and tp==1 and (z.get('rescore_backend','lt')!=backend or bool(z.get('full_head_audit'))!=full_audit or z.get('execution_mode')!=head_mode):raise RuntimeError('requested rescore backend/audit/execution mode not confirmed')
    if tp==1 and mode=='speed':
        if z.get('tp1_rescore_mode','native')!=tp1_rescore:
            raise RuntimeError('requested TP1 rescore mode not confirmed')
        if tp1_rescore=='direct_fused' and sorted(z.get('paths',[]))!=sorted(z.get('direct_fused_ms',[])):
            raise RuntimeError('TP1 direct fused capture shapes not confirmed')
    if tp==1 and mode=='speed' and bool(z.get('padding_enabled'))!=padding_enabled(head_mode,tp):raise RuntimeError('requested M-padding policy not confirmed')
    if not reference_only and tp==1 and bool(z.get('profile_enabled'))!=bool(a.get('tp_profile')):raise RuntimeError('requested TP1 profiling mode not confirmed')
    if not reference_only and tp==1 and z.get('graph_memory','legacy')!=graph_memory:raise RuntimeError('requested graph memory mode not confirmed')
    if tp==1 and mode=='speed' and graph_memory=='compact' and (not z.get('compact_graph_memory') or sorted(z.get('compact_cross_shape_checked_ms',[]))!=sorted(z.get('paths',[]))):
        raise RuntimeError('compact graph memory startup cross-shape checks not confirmed')
    if mode=='speed' and any(bool(q.get('shared_workspace'))!=(workspace=='shared') for q in ([z] if tp==1 else [r['meta'] for r in d])):
        raise RuntimeError('requested workspace mode not confirmed on every rank')
    shapes=z.get('paths',[]) if tp==1 else z.get('collective_graph_shapes',[])
    if mode=='speed' and any(q.get('variant')!=expected_variant for q in ([z] if tp==1 else [r['meta'] for r in d])):raise RuntimeError('requested head variant not confirmed on every rank')
    if tp==2 and mode=='speed' and any(bool(r['meta'].get('tp2_query_fallback'))!=bool(a.get('tp2_query_fallback')) for r in d):raise RuntimeError('requested query fallback not confirmed on every rank')
    if tp==2 and mode=='speed' and any(bool(r['meta'].get('padding_enabled'))!=padding_enabled(head_mode,tp) for r in d):raise RuntimeError('requested TP2 M-padding policy not confirmed on every rank')
    if tp==2 and mode=='speed' and any(bool(r['meta'].get('mixed_prefill_enabled'))!=bool(a.get('mixed_prefill',True)) for r in d):raise RuntimeError('requested TP2 mixed-prefill mode not confirmed on every rank')
    if tp==2 and mode=='speed' and a.get('tp2_query_fallback') and any(r['meta'].get('tp2_query_mode')!=a.get('tp2_query_mode') or r['meta'].get('tp2_seed_mode','native')!=a.get('tp2_seed_mode','native') or bool(r['meta'].get('tp2_query_shadow'))!=bool(a.get('tp2_query_shadow')) for r in d):raise RuntimeError('requested query variant or shadow not confirmed on every rank')
    if mode=='speed' and not shapes:raise RuntimeError('no qualified LightHead M')
    write(root/'startup.json',d)
    native_hits=z.get('cache_hit_ms',[]);native_fresh=z.get('profiled_ms',[])
    if tp==2 and mode=='speed':
        native_hits=sorted(set(native_hits)&set(d[1]['meta'].get('cache_hit_ms',[])))
        native_fresh=sorted(set(native_fresh)|set(d[1]['meta'].get('profiled_ms',[])))
    if cases is None:
        evaluate_case(cfg,llm,SamplingParams,kw,flush,shapes,native_hits,native_fresh,root,progress)
    else:
        # One engine per mode/repeat. Diagnostics are written by GPU workers
        # to the session root, then snapshotted per case after its own warmup.
        for path in cases:
            case=json.loads(Path(path).read_text()); ca=case['settings']; cr=Path(case['root'])
            if (case['mode']!=mode or case.get('batch_invariant') or case.get('trace')
                    or bool(case.get('verification'))!=bool(cfg.get('verification'))
                    or bool(case.get('timed_benchmark'))!=bool(cfg.get('timed_benchmark'))
                    or ca.get('rescore_backend','lt')!=backend or ca.get('workspace','private')!=workspace or resolve_graph_memory(ca.get('graph_memory'),tp,head_mode)!=graph_memory or bool(ca.get('mixed_prefill',True))!=bool(a.get('mixed_prefill',True)) or bool(ca.get('skip_padding_rows',True))!=bool(a.get('skip_padding_rows',True)) or bool(ca.get('tp1_query_rescue',True))!=bool(a.get('tp1_query_rescue',True)) or validate_tp1_rescore(ca.get('tp1_rescore_mode','native'),tp=tp,performance=head_mode=='performance',split_bits=ca.get('split_int8_high_bits'),dtype=ca.get('dtype'))!=tp1_rescore or ca.get('seed_mode','native')!=a.get('seed_mode','native') or bool(ca.get('tp1_prune_bounds',True))!=bool(a.get('tp1_prune_bounds',True)) or ca.get('progressive_base_bits',5)!=progressive_bits or ca.get('progressive_refinements',3)!=refinements or ca.get('split_int8_high_bits')!=split_bits or ca.get('split_int8_mode','split')!=split_mode or ca.get('split_int8_tile',32)!=split_tile or bool(ca.get('tp2_query_fallback'))!=bool(a.get('tp2_query_fallback')) or (a.get('tp2_query_fallback') and ca.get('tp2_query_mode')!=a.get('tp2_query_mode')) or ca.get('tp2_seed_mode','native')!=a.get('tp2_seed_mode','native') or bool(ca.get('tp2_query_shadow'))!=bool(a.get('tp2_query_shadow')) or bool(ca.get('tp_profile'))!=bool(a.get('tp_profile')) or ca['tp']!=tp or ca['concurrency']>a['concurrency']):
                raise ValueError('incompatible reusable case')
            progress(f"Reusing engine for C={ca['concurrency']}")
            write(cr/'engine_args.json',kw);write(cr/'startup.json',d)
            evaluate_case(case,llm,SamplingParams,kw,flush,shapes,native_hits,native_fresh,root,progress)


def evaluate_case(cfg,llm,SamplingParams,kw,flush,shapes,native_hits,native_fresh,stream_root,progress):
    from lighthead.integration.vllm.offline import lengths
    a=cfg['settings'];root=Path(cfg['root']);mode=cfg['mode'];tp=a['tp']
    bank=json.loads(Path(a['workload']).read_text())['prompts'];rows=[];tokens=[];texts=[]
    verify=bool(cfg.get('verification'))
    startup_diag=bool(a.get('startup_diagnostics'))
    if startup_diag:from lighthead.integration.startup_diagnostics import phase
    if (verify or cfg.get('timed_benchmark')) and llm.llm_engine.has_unfinished_requests():raise RuntimeError('engine not idle before case')
    for i in range(a['waves']+1):
        c=a['concurrency'];ls=lengths(c,a['warmup_output_len'] if i==0 else a['output_len'],a['staggered']);start=i*c;ps=bank[start:start+c]
        params=[SamplingParams(n=1,temperature=a['temperature'],top_k=a['sample_k'],top_p=a['top_p'],min_p=0.,repetition_penalty=1.,frequency_penalty=0.,presence_penalty=0.,seed=a['seed']+start+j,max_tokens=ls[j],ignore_eos=True,skip_special_tokens=False) for j in range(c)]
        progress(f'{"Warmup" if i==0 else "Verification generation" if verify else "Measured generation"} {i}/{a["waves"]}: {sum(ls)} output tokens across {c} requests')
        if startup_diag:phase(stream_root,'wave_start',mode=mode,c=c,wave=i,tokens=sum(ls))
        t=time.perf_counter()
        if cfg.get('stream') and i>0:
            from vllm.sampling_params import RequestOutputKind
            from .stream_demo import generate_stream, append_event
            # The engine emits incremental detokenized text during real E2E decode.
            out=generate_stream(llm.llm_engine,ps,params,
                lambda event:append_event(stream_root/'stream.jsonl',event),RequestOutputKind.CUMULATIVE)
        else:
            out=llm.generate([dict(prompt_token_ids=x) for x in ps],params,use_tqdm=False)
        elapsed=time.perf_counter()-t
        if startup_diag:
            phase(stream_root,'wave_end',mode=mode,c=c,wave=i,tokens=sum(ls),seconds=elapsed,flush_index=flush.index+1)
        if len(out)!=c or any(len(o.outputs)!=1 or len(o.outputs[0].token_ids)!=n or list(o.prompt_token_ids)!=p for o,p,n in zip(out,ps,ls)):raise RuntimeError('request alignment/length mismatch')
        progress(f'Generation {i} complete; collecting diagnostics')
        d=flush(reset=i==0)
        if i==0:
            if cfg.get('trace'):
                replies=llm.collective_rpc('lighthead_install_trace',timeout=120,args=(str(root),bool(cfg.get('shadow'))))
                if sorted(r['rank'] for r in replies)!=list(range(tp)) or any(r['shadow']!=bool(cfg.get('shadow')) for r in replies):raise RuntimeError('trace install failed')
            continue
        tokens.extend([list(o.outputs[0].token_ids) for o in out])
        if verify or cfg.get('timed_benchmark'):
            texts.extend([o.outputs[0].text for o in out]);write(root/'texts.json',texts)
        row=dict(wave=i,tokens=sum(ls))
        if not (cfg.get('trace') or verify):row.update(seconds=elapsed,tok_s=sum(ls)/elapsed)
        if cfg.get('reference_timing'):row.update(reference_seconds=elapsed)
        rows.append(row);csvwrite(root/'waves.csv',rows);write(root/'tokens.json',tokens)
        print('[diagnostic generation]' if (cfg.get('trace') or verify) else '[public plugin evaluation]',mode,c,i,row.get('tok_s',row['tokens']),flush=True)
    if tp==1:
        from lighthead.integration.shape_policy import attempted_shapes
        counts=d['counts'];actual_ms=attempted_shapes(counts,shapes)
        from lighthead.research.fallback_report import tp1_row_counts
        per_shape={m:tp1_row_counts(counts,m) for m in actual_ms}
        fast=sum(z['compact_fast_tokens'] for z in per_shape.values());attempts=sum(m*counts.get(f'lighthead_runtime_m{m}_attempted',0) for m in actual_ms)
        coverage={str(m):dict(attempted=counts.get(f'lighthead_runtime_m{m}_attempted',0),compact_fast=counts.get(f'lighthead_runtime_m{m}_route0',0)+counts.get(f'lighthead_runtime_m{m}_route5',0),fast_rows=z['compact_fast_tokens']) for m,z in per_shape.items()}
    else:
        z=d[0]['shapes'];actual_ms=sorted(set(shapes)|{int(m) for m in z});fast=sum(m*z.get(str(m),{}).get('global_fast',0) for m in actual_ms);attempts=sum(m*(z.get(str(m),{}).get('global_fast',0)+z.get(str(m),{}).get('global_fallback',0)) for m in actual_ms)
        coverage={str(m):dict(attempted=z.get(str(m),{}).get('global_fast',0)+z.get(str(m),{}).get('global_fallback',0),compact_fast=z.get(str(m),{}).get('global_fast',0)) for m in actual_ms}
        if a.get('tp2_query_fallback'):
            fields=('attempted_rows','fast_rows','primary_rows','sparse_rescue_rows','dense_fallback_rows','full_stock_rows','compact_sampler_rescue_rows')
            coverage={str(m):{**coverage[str(m)],**{key:z.get(str(m),{}).get(key,0) for key in fields}} for m in actual_ms}
            fast=sum(v['fast_rows'] for v in coverage.values());attempts=sum(v['attempted_rows'] for v in coverage.values())
    write(root/'diagnostics.json',d)
    if tp==1 and a.get('tp_profile'):
        from .tp1_profile_report import validate_profile,shape_rows
        profile_rows=d['loaded']['lighthead_runtime'].get('profile',[])
        validate_profile(profile_rows,mode,attempts,fast)
        csvwrite(root/'profile_by_shape.csv',shape_rows(profile_rows,c=a['concurrency'],mode=mode,path='.'))
    if a.get('audit_head'):
        audited=sum(m*counts.get(f'lighthead_runtime_m{m}_audited',0) for m in shapes)
        if audited!=attempts or counts.get('lighthead_runtime_bad',0) or not audited:
            raise RuntimeError('incomplete or failed full head audit')
    if mode=='speed' and attempts<=0:print('[LightHead] No eligible attempt observed; reporting bypass-only timing, not an acceleration claim.',flush=True)
    elif mode=='speed' and fast<=0:print('[LightHead] No compact fast route observed; reporting fallback-only timing, not an acceleration claim.',flush=True)
    total=sum(x['tokens'] for x in rows)
    result=dict(complete=True,benchmark_mode=a.get('benchmark_mode','speed'),rescore_backend='lt',diagnostic_only=bool(cfg.get('trace') or verify),mode=mode,tokens=total,qualified_ms=shapes,compact_fast_tokens=fast,attempted_tokens=attempts,coverage=coverage,profile=bool(a.get('tp_profile')),native_cache_hit_ms=native_hits,native_fresh_ms=native_fresh)
    metas=[d['loaded']['lighthead_runtime']] if tp==1 else [r['meta'] for r in d]
    result['lighthead_mode']=metas[0].get('execution_mode',a.get('lighthead_mode','performance'))
    result['reference_only']=bool(metas[0].get('reference_only'))
    if all('reference_precision' in meta for meta in metas):
        result['reference_precision']=[meta['reference_precision'] for meta in metas]
    if mode=='speed':
        from .fallback_report import fallback_report
        report,by_shape=fallback_report(d,tp,shapes,total,attempts,fast,bool(a.get('tp2_query_fallback')))
        result['fallback']=report
        write(root/'fallback.json',dict(summary=report,shapes=by_shape))
        csvwrite(root/'fallback_by_shape.csv',by_shape)
    result['workspace']=a.get('workspace','private')
    result['graph_memory']=metas[0].get('graph_memory','legacy')
    result['mixed_prefill_enabled']=metas[0].get('mixed_prefill_enabled',False)
    result['skip_padding_rows_enabled']=metas[0].get('skip_padding_rows_enabled',False)
    result['query_rescue_ms']=metas[0].get('query_rescue_ms',[])
    if tp==1:
        result['tp1_rescore_mode']=a.get('tp1_rescore_mode','native')
        result['direct_fused_ms']=metas[0].get('direct_fused_ms',[])
        result['direct_exact_ms']=metas[0].get('direct_exact_ms',[])
        result['direct_token_ms']=metas[0].get('direct_token_ms',[])
        result['direct_rescue_caps']=metas[0].get('direct_rescue_caps',{})
        result['seed_modes']=metas[0].get('seed_modes',{})
        if a.get('verify_serving_optimizations') or highm:
            result['serving_optimizations']=dict(
                dynamic_sampling=metas[0].get('dynamic_sampling',False),
                initial_token_certificate=metas[0].get('initial_token_certificate',{}),
                direct_skip_compact_sampler_ms=metas[0].get('direct_skip_compact_sampler_ms',[]),
                directed_seed_tile_requested=metas[0].get('directed_seed_tile_requested',{}),
                refine_balance_ms=metas[0].get('refine_balance_ms',[]),
                refine_balance_last=metas[0].get('refine_balance_last',{}))
    result['pruned_bounds_ms']=metas[0].get('pruned_bounds_ms',[])
    result['workspace_shared_active']=all(bool(z.get('shared_workspace')) for z in metas)
    for key in ('additional_bytes','additional_allocated_bytes','additional_reserved_bytes','shared_workspace_bytes'):
        result[key+'_per_rank']=[z.get(key,0) for z in metas]
    if tp==2 and a.get('tp2_query_fallback'):
        result['tp2_query_fallback']=True
        result['tp2_query_mode']=a.get('tp2_query_mode')
        result['tp2_seed_mode']=a.get('tp2_seed_mode','native')
        result.update({key:sum(v[key] for v in coverage.values()) for key in fields})
    if tp==2 and a.get('tp2_query_shadow'):
        shadow_fields=('shadow_checked_rows','shadow_mismatch_rows','shadow_native_not_in_packet','shadow_ref_rank_bad','shadow_actual_rank_bad')
        from lighthead.integration.tensor_parallel.query_shadow_audit import FIELDS,MAX_FIELDS,FAIL_FIELDS
        shadow_fields+=FIELDS
        shadow=[{key:(max if key in MAX_FIELDS else sum)(rank['shapes'].get(str(m),{}).get(key,0) for m in actual_ms) for key in shadow_fields} for rank in d]
        if shadow[0]!=shadow[1] or shadow[0]['shadow_checked_rows']!=attempts-result['full_stock_rows'] or not shadow[0]['shadow_checked_rows']:
            raise RuntimeError('TP2 query shadow coverage incomplete')
        if shadow[0]['shadow_topk_checked_rows']!=shadow[0]['shadow_checked_rows']:
            raise RuntimeError('TP2 full top-k shadow coverage incomplete')
        result.update(shadow[0]);result['same_state_native']=True
        result['same_state_topk_audit']=True
        result['shadow_topk_audit_pass']=not any(shadow[0][key] for key in FAIL_FIELDS)
        result['shadow_token_match_pct']=100*(1-result['shadow_mismatch_rows']/result['shadow_checked_rows'])
    if a.get('audit_head'):result.update(head_audited_tokens=audited,head_audit_bad=counts.get('lighthead_runtime_bad',0))
    if not (cfg.get('trace') or verify):
        seconds=sum(x['seconds'] for x in rows);result.update(seconds=seconds,tok_s=total/seconds)
    if verify:result.update(batch_invariant=None,head_reference='pytorch_native',effective_linear_backend=kw['linear_backend'])
    if cfg.get('reference_timing'):
        seconds=sum(x['reference_seconds'] for x in rows)
        result.update(reference_seconds=seconds,reference_tok_s=total/seconds,reference_timing_only=True)
    write(root/'result.json',result)


def parser(verify, same_state=False):
    p=argparse.ArgumentParser(allow_abbrev=False,description=('Verify Native and LightHead token IDs on identical hidden states (no timing)' if same_state else 'Compare generated token IDs, including Stock repeat' if verify else 'Measure public LightHead throughput and compare the same generated token IDs and texts'), epilog=('To reuse a workload: verify_same_state.py --from-run RUN --out NEW_RUN [--batch-sizes ...]' if same_state else None))
    if verify:p.add_argument('--from-run',type=Path,help='Compare existing complete benchmark run without GPUs')
    p.add_argument('--model',help='Hugging Face model ID or local checkpoint directory');p.add_argument('--trust-remote-code',action='store_true',help='Allow trusted checkpoint Python code (required for the native Qwen4 tokenizer)');p.add_argument('--out',type=Path);p.add_argument('--tp',type=int,choices=[1,2],default=1);p.add_argument('--batch-sizes',type=int,nargs='+',default=[1,2,4,8,16]);p.add_argument('--max-m',type=int,choices=range(1,65),default=None,help='default: largest requested concurrency');p.add_argument('--head-shapes',type=int,nargs='+',help='exact M shapes to qualify/capture; TP1 performance can pad intermediate M');p.add_argument('--dtype',choices=['auto','half','bfloat16'],default='auto',help='default: checkpoint native FP16/BF16');p.add_argument('--waves',type=int,default=1,help='measured waves per engine (default: 1)');p.add_argument('--input-len',type=int,default=128);p.add_argument('--output-len',type=int,default=512);p.add_argument('--warmup-output-len',type=int,default=64);p.add_argument('--max-model-len',type=int,default=None,help='default: at least 1024, large enough for the workload');p.add_argument('--seed',type=int,default=1270000);p.add_argument('--sample-k',type=int,default=20);p.add_argument('--seed-count',type=int,default=32);p.add_argument('--top-p',type=float,default=.95);p.add_argument('--temperature',type=float,default=.6);p.add_argument('--gpu-memory-utilization',type=float,default=.6);p.add_argument('--kv-cache-memory-bytes',type=int,default=4294967296);p.add_argument('--linear-backend',choices=['marlin','humming','auto'],default='auto',help='Let vLLM select the quantization backend by default');p.add_argument('--stock-repeats','--vanilla-repeats',dest='stock_repeats',type=int,default=2 if verify else 1) if not same_state else p.set_defaults(stock_repeats=1);p.add_argument('--speed-repeats',type=int,default=1);p.add_argument('--prompts',type=Path);p.add_argument('--random-input',action='store_true');p.add_argument('--fixed-m',action='store_true',default=not (verify or same_state),help='Equal output lengths (default for speed benchmarks)');p.add_argument('--assume-rn',action='store_true')
    p.add_argument('--lighthead-mode',choices=['performance','strict'],default=os.getenv('LIGHTHEAD_MODE','performance'),help='TP1 performance pads missing M; strict uses qualified exact M only')
    p.add_argument('--no-mixed-prefill',dest='mixed_prefill',action='store_false',help='TP1/TP2 fixed-request performance ablation: bypass non-decode schedules')
    p.add_argument('--no-skip-padding-rows',dest='skip_padding_rows',action='store_false',help='Performance ablation: evaluate every padded Graph row (TP1 / TP2 query fallback)')
    p.add_argument('--seed-mode',choices=['auto','native','directed'],default=os.getenv('LIGHTHEAD_SEED_MODE','auto'),help='Shared TP1 seed intervals: auto uses directed row-local at M>=8; native restores seed union GEMM')
    p.add_argument('--tp1-rescore-mode',choices=TP1_RESCORE_MODES,default='auto',help='Auto: interval-certified final token at M>=16 for ordinary FP16; native disables it; direct_fused is the legacy empirical experiment')
    p.add_argument('--no-tp1-query-rescue',dest='tp1_query_rescue',action='store_false',help='Disable bounded TP1 performance query rescue')
    p.add_argument('--no-tp1-prune-bounds',dest='tp1_prune_bounds',action='store_false',help='Disable fixed-cutoff TP1 performance bound write pruning')
    p.add_argument('--tp2-capacity-policy',choices=['reference','adaptive'],default='reference');p.add_argument('--tp2-capacity',type=int,choices=[0,64,96,128,192,256,384,512,768,1024,1536,2048],default=0);p.add_argument('--tp2-assets',type=Path,help='developer-only: reuse exact prior rank assets');p.add_argument('--tp-profile',action='store_true',help='TP1/TP2 diagnostic CUDA event timing; not a normal throughput benchmark') if not same_state else p.set_defaults(tp_profile=False)
    if not same_state:p.add_argument('--allow-multiprocessing',action='store_true',help=BENCHMARK_MP_HELP)
    if not verify and not same_state:
        p.add_argument('--tp1-candidate-oracle',action='store_true',help='TP1 --tp-profile only: compare true raw/capped top-k and exact cutoff union sizes after timing')
    p.add_argument('--tp2-seed-mode',choices=['native','rowwise','rowwise_splitk'],default='native',help='Experimental per-query seed projection (requires optimized TP2 query mode)')
    p.add_argument('--tp2-query-mode',choices=TP2_QUERY_MODES,default=None,help='default: direct_fused_global for ordinary TP2 progressive benchmarks')
    p.add_argument('--tp2-query-fallback',action=argparse.BooleanOptionalAction,default=None,help='TP2 query-local rescue (default: enabled for ordinary progressive TP2; --no-tp2-query-fallback for original batch fallback)')
    p.add_argument('--progressive-base-bits',type=int,choices=(5,6,7),default=BASE_BITS,help='TP1/TP2 progressive coarse bit width (default 5)')
    p.add_argument('--progressive-refinements',type=int,choices=(1,2,3),default=REFINEMENTS,help='TP1 progressive residual stages (default 3)')
    p.add_argument('--split-int8-high-bits',type=int,choices=range(3,9),help='FP16 TP1/TP2: 3..7 split; 8 direct. BF16 TP1: 8 direct only')
    p.add_argument('--split-int8-mode',choices=['split','fused','persistent'],default='split',help='Experimental screening/refinement launch strategy')
    p.add_argument('--split-int8-tile',type=int,choices=[16,32,64,128],default=32,help='Vocabulary tile size for fused/persistent modes')
    p.add_argument('--workspace',choices=['private','shared'],default=None,help='Fixed-address scratch sharing: default shared for TP1, private for TP2')
    p.add_argument('--graph-memory',choices=['legacy','compact'],default=os.getenv('LIGHTHEAD_GRAPH_MEMORY'),help='TP1 graph storage layout; default compact in performance, legacy in strict')
    if same_state:p.add_argument('--audit-head',action='store_true',help='TP1 untimed: additionally audit bounds, seed bits, candidates, FP16 logits and filtered logits')
    if same_state:
        opt=p.add_mutually_exclusive_group()
        opt.add_argument('--verify-serving-optimizations',action='store_true',help='Untimed TP1 FP16 native shadow of dynamic sampling, tiled early exit, grouped seeds and compact sampler skip')
        opt.add_argument('--verify-highm',choices=['balance','mid','both'],help='Untimed TP1 FP16 dynamic native shadow of tiled early exit with the selected new high-M refinement experiment')
    if not verify and not same_state:
        p.add_argument('--startup-diagnostics',action='store_true',help='TP2 only: record external GPU telemetry, startup memory snapshots, Python graph replay counts and each wave time')
        p.add_argument('--native-cache-dir',type=Path,help='With --startup-diagnostics: isolate Native settings only, without clearing the shared asset cache')
        p.add_argument('--per-c-engine',action='store_true',help='Use the legacy separate engine per C rather than one shared engine per mode/repeat')
        p.add_argument('--compare-qrita',action='store_true',help='Add an unmodified vLLM Qrita baseline (TP1 offline, FlashInfer disabled)')
        p.add_argument('--require-match',action='store_true',help='Exit 2 on observed E2E mismatch; throughput remains valid')
    p.set_defaults(benchmark_mode='speed',rescore_backend='lt')
    return p


def resolve_benchmark_defaults(a):
    """Resolve conditional defaults before validating/serializing benchmark settings."""
    if getattr(a,'max_m',None) is None:a.max_m=max(a.batch_sizes)
    a.tp1_rescore_mode=validate_tp1_rescore(getattr(a,'tp1_rescore_mode','auto'),tp=a.tp,
        performance=getattr(a,'lighthead_mode','performance')=='performance' and not getattr(a,'audit_head',False),
        split_bits=getattr(a,'split_int8_high_bits',None),dtype=getattr(a,'dtype',None))
    if getattr(a,'tp1_candidate_oracle',False):
        if a.tp1_rescore_mode in ('direct_fused','direct_exact','direct_token'):raise ValueError('TP1 candidate oracle requires native union rescore')
        a.tp1_rescore_mode='native'
    a.tp2_query_fallback,a.tp2_query_mode=tp2_query_defaults(a.tp,
        performance=getattr(a,'lighthead_mode','performance')=='performance' and not getattr(a,'audit_head',False),
        split_bits=getattr(a,'split_int8_high_bits',None),diagnostic=True,
        seed_mode=getattr(a,'tp2_seed_mode','native'),
        fallback=getattr(a,'tp2_query_fallback',None),mode=getattr(a,'tp2_query_mode',None))
    # Fixed-M cases only visit the requested steady-state shapes. Other
    # schedules retain the full capture policy (including intermediate M).
    if getattr(a,'head_shapes',None) is None and getattr(a,'fixed_m',False):
        a.head_shapes=sorted(set(a.batch_sizes))
    return a


def resolve_checkpoint_dtype(a,config):
    from lighthead.core.metadata.split_variant import validate_variant_dtype
    a.dtype=resolve_dtype(a.dtype,config)
    a.tp1_rescore_mode=validate_tp1_rescore(a.tp1_rescore_mode,tp=a.tp,
        performance=a.lighthead_mode=='performance' and not getattr(a,'audit_head',False),
        split_bits=a.split_int8_high_bits,dtype=a.dtype)
    validate_variant_dtype(a.tp,a.dtype,a.split_int8_high_bits)
    if a.dtype=='bfloat16' and ((a.tp==2 and (not a.tp2_query_fallback or a.tp2_seed_mode!='native'))
                              or not 2.**-20<=a.temperature<=2.**20):
        raise ValueError('BF16 requires bounded temperature and (for TP2) query fallback with native seed')
    print(f'[benchmark] resolved dtype={a.dtype}; linear_backend={a.linear_backend}; '
          f'INT{a.progressive_base_bits}; refinements={a.progressive_refinements}; '
          f'TP2 query={a.tp2_query_mode if a.tp2_query_fallback else "off"}; M={a.head_shapes or "auto"}',flush=True)
    return a


def apply_benchmark_mode(a):
    """Resolve the single supported backend and workspace defaults."""
    a.benchmark_mode='speed'
    a.rescore_backend='lt'
    from lighthead.integration.shape_policy import execution_mode
    a.lighthead_mode=execution_mode(getattr(a,'lighthead_mode',None) or os.getenv('LIGHTHEAD_MODE'))
    if a.tp>1 and a.lighthead_mode=='strict':raise ValueError('strict LightHead acceleration requires --tp 1; use stock for strict TP>=2')
    from lighthead.native.lt_backend.workspace import resolve_workspace,resolve_graph_memory
    a.graph_memory=resolve_graph_memory(getattr(a,'graph_memory',None),a.tp,a.lighthead_mode)
    a.workspace=resolve_workspace(getattr(a,'workspace',None),a.tp)
    return a


def run(a):
    a.multiprocessing_override=benchmark_multiprocessing_override(getattr(a,'allow_multiprocessing',False))
    a.vllm_enable_v1_multiprocessing=os.getenv(BENCHMARK_MP_ENV)
    if a.multiprocessing_override:
        print('[benchmark] WARNING: multiprocessing reproducibility check bypassed. '
              'Use throughput results for performance comparison; independent token agreement may vary.',flush=True)
    apply_benchmark_mode(a)
    resolve_benchmark_defaults(a)
    startup_diag=bool(getattr(a,'startup_diagnostics',False))
    native_cache=getattr(a,'native_cache_dir',None)
    if startup_diag and (a.tp!=2 or a.tp_profile):
        raise ValueError('--startup-diagnostics requires TP2 and no --tp-profile')
    if native_cache is not None:
        if not startup_diag:raise ValueError('--native-cache-dir requires --startup-diagnostics')
        a.native_cache_dir=native_cache.expanduser().resolve()
    compare_qrita=bool(getattr(a,'compare_qrita',False))
    if compare_qrita and (a.tp!=1 or os.getenv('VLLM_ENABLE_V1_MULTIPROCESSING')!='0' or not 0<a.top_p<1 or a.tp_profile):
        raise ValueError('--compare-qrita requires TP1, VLLM_ENABLE_V1_MULTIPROCESSING=0, active top-p and no profiling')
    from lighthead.integration.vllm.workload import bank_tokens
    from lighthead.integration.vllm.contract import resolve_evaluation_model
    from .e2e_accuracy import shared_settings, run_worker
    # Probe in a child so CUDA is not initialized in the benchmark parent.
    previous=os.environ.get('CUDA_VISIBLE_DEVICES')
    probe=subprocess.run([sys.executable,'-c','import torch; print(torch.cuda.device_count())'],capture_output=True,text=True)
    if probe.returncode:
        raise RuntimeError('CUDA device discovery failed: '+probe.stderr.strip())
    count=int(probe.stdout.strip().splitlines()[-1])
    if count<a.tp:
        raise RuntimeError(f'TP={a.tp} requires {a.tp} GPUs, but only {count} are visible. CUDA_VISIBLE_DEVICES={previous!r}. Expose more GPUs or reduce --tp.')
    if count>a.tp or previous is None:
        devices=previous.split(',') if previous is not None else list(map(str,range(count)))
        selected=','.join(devices[:a.tp])
        os.environ['CUDA_VISIBLE_DEVICES']=selected
        print(f'[benchmark] TP={a.tp}: CUDA_VISIBLE_DEVICES automatically adjusted: {previous!r} -> {selected}',flush=True)
    else:
        print(f'[benchmark] TP={a.tp}: CUDA_VISIBLE_DEVICES={previous}',flush=True)
    out=a.out.resolve()
    if out.exists():raise FileExistsError(f'Output directory already exists: {out}')
    # The worker still loads the resolved local snapshot; reporting retains the
    # original CLI model ID and actual revision independently of the cache path.
    from lighthead.data.model_cache import model_metadata
    requested_model=a.model
    a.model,config=resolve_evaluation_model(requested_model,performance=a.lighthead_mode=='performance' and not getattr(a,'audit_head',False))
    identity=model_metadata(requested_model,a.model,os.environ.get('MODEL_REVISION','main'))
    for key,value in identity.items():setattr(a,key,value)
    resolve_checkpoint_dtype(a,config)
    if a.tp2_assets:a.tp2_assets=a.tp2_assets.resolve()
    out.mkdir(parents=True,exist_ok=False)
    # Profiling is a separate diagnostic, not a regular speed/equality run.
    # TP1 profiles reset per case and reuse the same engine/captures as normal
    # throughput runs. Preserve the existing TP2 per-C diagnostic behavior.
    reuse=not (getattr(a,'per_c_engine',False) or (a.tp_profile and a.tp==2))
    jobs=[];rows=[];prepared=[]
    def save(complete=False):
        write(out/'manifest.json',dict(complete=complete,**identity,tp=a.tp,engine_reuse=reuse,fixed_m=a.fixed_m,multiprocessing_override=a.multiprocessing_override,vllm_enable_v1_multiprocessing=a.vllm_enable_v1_multiprocessing,profile=bool(a.tp_profile),startup_diagnostics=startup_diag,native_cache_dir=str(a.native_cache_dir) if native_cache is not None else None,combined_e2e=True,lighthead_mode=a.lighthead_mode,benchmark_mode=getattr(a,'benchmark_mode','speed'),rescore_backend=a.rescore_backend,workspace=getattr(a,'workspace','private'),graph_memory=a.graph_memory,mixed_prefill=getattr(a,'mixed_prefill',True),skip_padding_rows=getattr(a,'skip_padding_rows',True),tp1_rescore_mode=getattr(a,'tp1_rescore_mode','native'),seed_mode=getattr(a,'seed_mode','native'),tp1_query_rescue=getattr(a,'tp1_query_rescue',True),tp1_prune_bounds=getattr(a,'tp1_prune_bounds',True),progressive_base_bits=getattr(a,'progressive_base_bits',5),progressive_refinements=getattr(a,'progressive_refinements',3),split_int8_high_bits=getattr(a,'split_int8_high_bits',None),split_int8_mode=getattr(a,'split_int8_mode','split'),split_int8_tile=getattr(a,'split_int8_tile',32),tp2_query_fallback=getattr(a,'tp2_query_fallback',False),tp2_query_mode=getattr(a,'tp2_query_mode',None),tp2_seed_mode=getattr(a,'tp2_seed_mode','native'),compare_qrita=compare_qrita,jobs=jobs))
        fields=list(dict.fromkeys(k for r in rows for k in r))
        csvwrite(out/'speed.csv',[{k:r.get(k) for k in fields} for r in sorted(rows,key=lambda r:(r['c'],r['mode']!='stock',r['repeat']))])
        reports=[r for r in rows if r['mode']=='speed']
        if reports:csvwrite(out/'fallback_summary.csv',sorted(reports,key=lambda r:(r['c'],r['repeat'])))
    save()
    for c in sorted(set(a.batch_sizes)):
        folder=out/f'c{c}';folder.mkdir();bank=bank_tokens(a,config,(a.waves+1)*c);workload=folder/'workload.json';write(workload,dict(prompts=bank,seed=a.seed))
        settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()};settings.update(concurrency=c,staggered=not a.fixed_m,workload=str(workload))
        prepared.append((c,folder,settings))
    groups=[prepared] if reuse else [[p] for p in prepared]
    bases={}
    for group in groups:
        engine=shared_settings([p[2] for p in group]) if reuse else group[0][2]
        for mode,repeats in [('stock',a.stock_repeats),('speed',a.speed_repeats)]+([('qrita',a.stock_repeats)] if compare_qrita else []):
            for i in range(1,repeats+1):
                name=f'{mode}{i}';paths=[];roots=[]
                for c,folder,settings in group:
                    root=folder/name;root.mkdir();f=root/'config.json'
                    write(f,dict(root=str(root),settings=settings,mode=mode,timed_benchmark=True,show_progress=True))
                    paths.append(str(f));roots.append((c,root))
                if reuse:
                    session=out/'engines'/name;session.mkdir(parents=True);f=session/'config.json'
                    write(f,dict(root=str(session),settings=engine,mode=mode,timed_benchmark=True,show_progress=True,cases=paths))
                else:session=roots[0][1];f=Path(paths[0])
                print(f'[benchmark] Starting {name}; C={[c for c,_ in roots]}',flush=True)
                log=session/'worker.log'
                if startup_diag:
                    from .startup_diagnostics import gpu_monitor
                    with gpu_monitor(session,True):rc=run_worker(f,log,show_progress=True)
                else:rc=run_worker(f,log,show_progress=True)
                if rc:raise RuntimeError(f'{name} failed; see {log}')
                for c,root in roots:
                    z=json.loads((root/'result.json').read_text());assert z['complete'] and not z.get('diagnostic_only')
                    if mode=='stock' and i==1:bases[c]=z['tok_s']
                    if mode=='qrita' and z.get('qrita_dispatch_confirmed') is not True:raise RuntimeError('unconfirmed Qrita result')
                    row=dict(c=c,mode=mode,repeat=i,tok_s=z['tok_s'],speedup_vs_stock1=z['tok_s']/bases[c],compact_fast_tokens=z['compact_fast_tokens'],attempted_tokens=z['attempted_tokens'],total_tokens=z['tokens'],profile=z.get('profile',False),lighthead_mode=z.get('lighthead_mode',a.lighthead_mode),native_cache_hit_ms=';'.join(map(str,z.get('native_cache_hit_ms',[]))),native_fresh_ms=';'.join(map(str,z.get('native_fresh_ms',[]))));row.update(z.get('fallback',{}));rows.append(row);print(row,flush=True)
                    jobs.append(dict(c=c,mode=mode,repeat=i,path=str(root.relative_to(out)),engine_log=str(log.relative_to(out))))
                    save()
    save(True)
    if startup_diag:
        from .startup_diagnostics import summarize
        summarize(out)
        print(f'[startup diagnostics] {out / "startup_waves.csv"}, startup_memory.csv, startup_gpu_waves.csv',flush=True)
    if a.tp_profile and a.tp==1:
        from .tp1_profile_report import collect
        detailed,summary=collect(out)
        csvwrite(out/'profile_by_shape.csv',detailed);csvwrite(out/'profile_summary.csv',summary)
        if getattr(a,'tp1_candidate_oracle',False):
            from .tp1_profile_report import candidate_oracle_rows
            rows=candidate_oracle_rows(detailed)
            if not rows:raise RuntimeError('candidate oracle produced no samples')
            csvwrite(out/'candidate_oracle.csv',rows)
    return out


def check_reference_precision(contracts,tp):
    """Reject missing or changed arithmetic settings before accepting a run."""
    if len(contracts)!=tp or any(not isinstance(x,dict) or 'at_model_load' not in x or 'current' not in x for x in contracts):
        raise RuntimeError('Native reference precision was not configured at model load on every rank')
    matmul=('tf32','fp16_reduced','bf16_reduced','fp16_accum','matmul_precision')
    for contract in contracts:
        loaded,current=contract['at_model_load'],contract['current']
        if any(k not in loaded or k not in current or loaded[k]!=current[k] for k in matmul):
            raise RuntimeError(f'Native matmul precision changed after model load: {contract}')


def compare_reference_precision(reference,actual):
    """Older artifacts have no precision record; never mix them with new ones."""
    a,b=reference.get('reference_precision'),actual.get('reference_precision')
    if a!=b:
        raise ValueError(f'Stock and LightHead reference precision differ: {a} != {b}')


def verify_run(root,out=None):
    root=Path(root);man=json.loads((root/'manifest.json').read_text())
    if man.get('complete') is not True:raise ValueError('complete benchmark run required')
    rows=[];details=[];statuses=[];ok=True
    for c in sorted({j['c'] for j in man['jobs']}):
        jobs=[j for j in man['jobs'] if j['c']==c];base=[j for j in jobs if j['mode']=='stock' and j['repeat']==1]
        if len(base)!=1 or not any(j['mode']=='speed' for j in jobs):raise ValueError(f'C={c} missing Stock or LightHead run')
        base=base[0];reference=json.loads((root/base['path']/'tokens.json').read_text());baseline_cfg=json.loads((root/base['path']/'config.json').read_text())['settings']
        baseline_result=json.loads((root/base['path']/'result.json').read_text()) if man.get('combined_e2e') else {}
        stock_checks=[];speed_checks=[];missing_ms=set()
        for job in jobs:
            if job==base or job['mode']=='qrita':continue
            folder=root/job['path'];cfg=json.loads((folder/'config.json').read_text());actual=json.loads((folder/'tokens.json').read_text())
            if cfg['settings']!=baseline_cfg:raise ValueError('workload/engine settings changed')
            r=compare(reference,actual)
            # New runs retain actual decoded strings as well as token IDs.
            ref_text=root/base['path']/'texts.json';act_text=folder/'texts.json'
            text_count=None;text_exact=None
            if ref_text.is_file() and act_text.is_file():
                x=json.loads(ref_text.read_text());y=json.loads(act_text.read_text())
                if len(x)!=len(reference) or len(y)!=len(actual) or any(not isinstance(t,str) for t in x+y):raise ValueError('invalid text coverage')
                text_count=sum(u==v for u,v in zip(x,y));text_exact=x==y
            elif man.get('combined_e2e'):raise ValueError('missing generated texts')
            if man.get('combined_e2e'):
                from .same_state import requests_for
                requests_for(baseline_cfg,reference);requests_for(cfg['settings'],actual)
                z=json.loads((folder/'result.json').read_text())
                compare_reference_precision(baseline_result,z)
                if job['mode']=='speed':
                    expected=range(1,c+1) if cfg['settings']['staggered'] else [c]
                    missing_ms.update(m for m in expected if z['coverage'].get(str(m),{}).get('fast_rows' if z.get('tp2_query_fallback') else 'compact_fast',0)<=0)
            exact=r['exact'] and text_exact is not False
            line=dict(c=c,mode=job['mode'],repeat=job['repeat'],**{k:v for k,v in r.items() if k!='first_differences'},exact_text_sequences=text_count,text_exact=text_exact,token_match_pct=100*r['matching_token_positions']/r['total_tokens'] if r['total_tokens'] else None)
            rows.append(line);details.append(dict(**line,first_differences=r['first_differences']))
            print(f"C={c} {job['mode']}{job['repeat']}: {'EXACT MATCH' if exact else 'DIFFERENT'} | tokens {r['matching_token_positions']}/{r['total_tokens']} | sequences {r['exact_sequences']}/{r['total_sequences']}"+(f" | texts {text_count}/{r['total_sequences']}" if text_count is not None else ''),flush=True)
            (stock_checks if job['mode']=='stock' else speed_checks).append(exact)
        status='STOCK_NONDETERMINISTIC' if stock_checks and not all(stock_checks) else 'MISMATCH' if not all(speed_checks) else 'INCOMPLETE' if missing_ms else 'MATCH_OBSERVED' if stock_checks else 'MATCH_NO_STOCK_REPEAT'
        ok &= all(stock_checks) and all(speed_checks) and not missing_ms
        summary=dict(c=c,status=status,stock_repeat_count=len(stock_checks),missing_fast_ms=';'.join(map(str,sorted(missing_ms))));statuses.append(summary);details.append(summary)
    dst=Path(out) if out else root;dst.mkdir(parents=True,exist_ok=True);csvwrite(dst/'token_comparison.csv',rows);write(dst/'token_comparison.json',dict(complete=True,all_observed_exact=bool(ok),multiprocessing_override=bool(man.get('multiprocessing_override')),details=details,note='Paired observation only, not an all-input guarantee; stock repeats can be non-deterministic.'))
    csvwrite(dst/'accuracy.csv',rows);csvwrite(dst/'status.csv',statuses)
    if man.get('combined_e2e') and not man.get('profile'):
        report=[]
        for r in rows:
            if r['mode']!='speed':continue
            c=r['c'];status=next(x for x in statuses if x['c']==c)
            b=next(j for j in man['jobs'] if j['c']==c and j['mode']=='stock' and j['repeat']==1)
            h=next(j for j in man['jobs'] if j['c']==c and j['mode']=='speed' and j['repeat']==r['repeat'])
            stock=json.loads((root/b['path']/'result.json').read_text());speed=json.loads((root/h['path']/'result.json').read_text())
            if not all(z.get('complete') and not z.get('diagnostic_only') and not z.get('profile') for z in (stock,speed)):raise ValueError('invalid timed result')
            n=r['total_sequences'];ratio=speed['tok_s']/stock['tok_s']
            report.append(dict(c=c,repeat=r['repeat'],benchmark_mode=man.get('benchmark_mode','speed'),rescore_backend=man.get('rescore_backend','lt'),stock_tok_s=stock['tok_s'],lighthead_tok_s=speed['tok_s'],speedup=ratio,speedup_pct=100*(ratio-1),
                matching_token_positions=r['matching_token_positions'],total_tokens=r['total_tokens'],token_match_pct=r['token_match_pct'],
                exact_sequences=r['exact_sequences'],total_sequences=n,sequence_match_pct=100*r['exact_sequences']/n,
                exact_text_sequences=r['exact_text_sequences'],text_match_pct=100*r['exact_text_sequences']/n,
                compact_fast_tokens=speed['compact_fast_tokens'],attempted_tokens=speed['attempted_tokens'],workspace=speed.get('workspace','private'),graph_memory=speed.get('graph_memory','legacy'),lighthead_mode=speed.get('lighthead_mode',man.get('lighthead_mode','legacy_exact')),lighthead_additional_allocated_bytes=max(speed.get('additional_allocated_bytes_per_rank',[0])),lighthead_additional_reserved_bytes=max(speed.get('additional_reserved_bytes_per_rank',[0])),lighthead_shared_workspace_bytes=max(speed.get('shared_workspace_bytes_per_rank',[0])),status='MATCH' if r['exact'] and r['text_exact'] is not False else 'UNMATCH',diagnostic_status=status['status'],missing_fast_ms=status['missing_fast_ms'],**speed.get('fallback',{})))
        csvwrite(dst/'summary.csv',report)
        print('\nC   vLLM w/o Qrita tok/s   LightHead tok/s    Gain    Token match    Exact texts    Status',flush=True)
        for r in report:
            print(f"{r['c']:2d}  {r['stock_tok_s']:21.2f}   {r['lighthead_tok_s']:15.2f}  {r['speedup_pct']:+6.2f}%   {r['token_match_pct']:10.2f}%   {r['exact_text_sequences']:5d}/{r['total_sequences']:<5d}  {r['status']} (run {r['repeat']})",flush=True)
    if man.get('compare_qrita'):
        from .qrita_report import report_qrita
        report_qrita(root,dst,man)
    return bool(ok)


def main(verify=False):
    p=parser(verify);a=p.parse_args()
    if verify and a.from_run:
        return 0 if verify_run(a.from_run,a.out) else 2
    if a.model is None or a.out is None:p.error('--model and --out required')
    try:
        benchmark_multiprocessing_override(a.allow_multiprocessing)
        resolve_benchmark_defaults(a)
    except ValueError as exc:p.error(str(exc))
    if a.dtype=='bfloat16' and ((a.tp==2 and (not a.tp2_query_fallback or a.tp2_seed_mode!='native')) or not 2.**-20<=a.temperature<=2.**20):p.error('experimental BF16 requires Lt, temperature 2^-20..2^20 and (for TP2) query fallback with native seed')
    if a.head_shapes is not None and (any(not 1<=m<=a.max_m for m in a.head_shapes) or not set(a.batch_sizes)<=set(a.head_shapes)):p.error('head shapes must include each tested concurrency and fit max-m')
    if a.head_shapes is None and a.max_m>16:
        from lighthead.integration.shape_policy import shapes
        from lighthead.integration.shape_policy import padding_enabled
        a.head_shapes=sorted(set(shapes(a.max_m,padding=padding_enabled(a.lighthead_mode,a.tp)))|set(a.batch_sizes))
    if a.lighthead_mode=='strict' and not(a.assume_rn or rn_assumptions_accepted()):p.error('strict mode requires --assume-rn or USE_LIGHTHEAD=1')
    if not (all(1<=m<=a.max_m<=64 for m in a.batch_sizes) and 1<=a.sample_k<=a.seed_count<=256 and a.seed_count*a.max_m<=2048 and 0<a.top_p<=1 and 0<a.temperature<float('inf') and min(a.waves,a.input_len,a.output_len,a.warmup_output_len,a.stock_repeats,a.speed_repeats)>0 and (a.max_model_len is None or a.max_model_len>=a.input_len+max(a.output_len,a.warmup_output_len))):p.error('invalid settings')
    if not verify:
        try:apply_benchmark_mode(a)
        except ValueError as exc:p.error(str(exc))
        print(f'[benchmark] mode={a.benchmark_mode} lighthead_mode={a.lighthead_mode} rescore={a.rescore_backend} workspace={a.workspace} graph_memory={a.graph_memory} fixed_output_lengths={a.fixed_m} per_c_engine={a.per_c_engine} vanilla_repeats={a.stock_repeats}',flush=True)
    if getattr(a,'compare_qrita',False) and (a.tp!=1 or os.getenv('VLLM_ENABLE_V1_MULTIPROCESSING')!='0' or not 0<a.top_p<1 or a.tp_profile):p.error('--compare-qrita requires TP1, VLLM_ENABLE_V1_MULTIPROCESSING=0, active top-p and no profiling')
    if a.tp2_seed_mode!='native' and not a.tp2_query_fallback:p.error('rowwise seed requires optimized TP2 query mode')
    if a.tp2_query_mode=='direct_fused_global' and a.tp2_seed_mode!='native':p.error('global threshold requires native seed')
    from lighthead.core.metadata.split_variant import head_variant,validate_variant_dtype
    try:
        head_variant(a.tp,a.progressive_base_bits,a.split_int8_high_bits,a.split_int8_mode,a.split_int8_tile,refinements=a.progressive_refinements)
        if a.dtype!='auto':validate_variant_dtype(a.tp,a.dtype,a.split_int8_high_bits)
    except ValueError as exc:p.error(str(exc))
    if a.tp2_query_fallback and (a.tp!=2 or a.split_int8_high_bits is not None):p.error('--tp2-query-fallback requires TP2 three-stage progressive INT5/6/7')
    if a.tp!=2 and (a.tp2_assets or a.tp2_capacity or a.tp2_capacity_policy!='reference'):p.error('TP2 options require --tp 2')
    if getattr(a,'tp1_candidate_oracle',False) and (a.tp!=1 or not a.tp_profile):p.error('--tp1-candidate-oracle requires --tp 1 --tp-profile')
    if verify and a.tp_profile:p.error('use benchmark_speed.py for diagnostic profiling')
    if a.tp2_assets and not (a.tp2_assets/'manifest.json').is_file():p.error('missing rank assets manifest')
    if a.tp2_capacity and a.tp2_capacity<max(a.sample_k,min(max(a.batch_sizes),a.max_m)*a.seed_count):p.error('TP2 capacity too small for seed union')
    root=run(a)
    if a.tp_profile:
        print('Diagnostic profiling run: not a normal throughput/equality result.',flush=True)
        if a.tp==1:print(f'TP1 GPU timing summaries: {root / "profile_summary.csv"} and {root / "profile_by_shape.csv"}',flush=True)
        return 0
    matched=verify_run(root)
    if not matched:print('Observed E2E mismatch or incomplete fast-path coverage; see status.csv. This does not by itself establish a Head error.',flush=True)
    return 2 if (verify or getattr(a,'require_match',False)) and not matched else 0

if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1]!='--worker':raise SystemExit('Use scripts/benchmark_speed.py or scripts/verify_tokens.py')
    worker(sys.argv[2])

