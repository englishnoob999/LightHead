"""Small, untimed TP1 pilot for selecting coarse bit width and refinement depth.

One stock engine, real selected hidden states, one stratified vocabulary panel.
Fit actual LightHead metadata once per coarse width; read all three progressive
snapshots. No full-head quantization, Native qualification or candidate graph
capture for losing variants. This is a prediction, never an admission proof.
"""
import argparse
import functools
import math
import os
import statistics
import time
from pathlib import Path

from lighthead.utils.common import write, csvwrite

EXTENSION_CLASS='lighthead.research.coarse_pilot.PilotWorkerExtension'
_CAPTURE=None


def estimate_count(forced_hits, random_hits, forced_n, random_n, vocab, *, z=1.96):
    """Exact forced stratum + uniform sample of its complement.

    Wilson is an approximate binomial upper limit, not a mathematical bound.
    In particular the sampled seed selection/geometry depends on the panel.
    """
    population=vocab-forced_n
    if not (0<=forced_hits<=forced_n<=vocab and 0<=random_hits<=random_n<=population):
        raise ValueError('invalid stratified counts')
    if random_n==population:return float(forced_hits+random_hits),float(forced_hits+random_hits)
    if not random_n:raise ValueError('empty random complement sample')
    p=random_hits/random_n
    upper=(p+z*z/(2*random_n)+z*math.sqrt(p*(1-p)/random_n+z*z/(4*random_n**2)))/(1+z*z/random_n)
    return forced_hits+population*p,forced_hits+population*max(p,min(1.,upper))


def cost_score(bits, n, m, seed_count, inputs, union, upper, capacity, *,
               refine_multiplier=8., uncertain_penalty=.25):
    """Cost in approximate dense-head units, NOT predicted microseconds.

    Coarse and residual code/scale traffic, seed and final gathered weights,
    plus dense fallback. Residual work is summed over queries, not unioned.
    Multipliers are heuristic, intentionally exposed for sensitivity analysis.
    """
    if not (bits in (5,6,7,8) and n>0 and 0<=union<=upper<=n+1e-6 and capacity>0):
        raise ValueError('invalid scoring geometry')
    # Per channel at qg=128; dense head is two bytes per channel.
    coarse=(bits/8+2/128)/2
    seed=min(1.,m*seed_count/n)
    refinement=refine_multiplier*(1/8+2/128)/2*sum(inputs)/n
    point_overflow=union>capacity
    upper_overflow=upper>capacity
    rescore=0. if point_overflow else min(1.,union/n)
    fallback=1. if point_overflow else uncertain_penalty if upper_overflow else 0.
    return dict(coarse_cost=coarse,seed_cost=seed,refine_cost=refinement,
                rescore_cost=rescore,fallback_cost=fallback,
                point_overflow=point_overflow,upper_overflow=upper_overflow,
                score=coarse+seed+refinement+rescore+fallback)


def benchmark_args(bits,depth):
    return ['--split-int8-high-bits','8'] if bits==8 else [
        '--progressive-base-bits',str(bits),'--progressive-refinements',str(depth)]


def rank_rows(rows, expected_shapes):
    """Equal weight per requested M; no silent rank of incomplete variants."""
    import collections
    groups=collections.defaultdict(list)
    for r in rows:groups[(r['bits'],r['refinements'],r['m'])].append(r)
    summary=[]
    for (bits,depth,m),rs in sorted(groups.items()):
        good=all(r['valid'] for r in rs)
        get=lambda k:statistics.mean(r[k] for r in rs)
        summary.append(dict(bits=bits,refinements=depth,m=m,batches=len(rs),valid=good,
            mean_initial_nonseed=get('initial_nonseed'),mean_terminal_nonseed=get('terminal_nonseed'),
            mean_union=get('union_estimate'),mean_union_upper=get('union_upper'),
            capacity=rs[0]['capacity'],
            estimated_overflow_pct=100*get('point_overflow'),
            upper_overflow_pct=100*get('upper_overflow'),
            mean_seed_slack=get('seed_slack'),
            missing_required_rows=sum(r['missing_required_rows'] for r in rs),
            interval_bad_rows=sum(r['interval_bad_rows'] for r in rs),
            mean_score=get('score') if good else None))
    per_shape={}
    for m in expected_shapes:
        ranked=sorted((s for s in summary if s['m']==m and s['valid']),
                      key=lambda s:(s['mean_score'],s['bits'],s['refinements']))
        if ranked:per_shape[str(m)]=ranked[0]
    variants=[]
    for bits,depth in sorted({(s['bits'],s['refinements']) for s in summary}):
        ss=[s for s in summary if (s['bits'],s['refinements'])==(bits,depth)]
        if {s['m'] for s in ss}==set(expected_shapes) and all(s['valid'] for s in ss):
            variants.append(dict(bits=bits,refinements=depth,
                score=statistics.mean(s['mean_score'] for s in ss),
                benchmark_args=benchmark_args(bits,depth)))
    variants.sort(key=lambda x:(x['score'],x['bits'],x['refinements']))
    return summary,dict(best=variants[0] if variants else None,ranked=variants,best_by_shape=per_shape)


class PilotWorkerExtension:
    def lighthead_tp1_flush_diagnostics(self,reset=False):
        from lighthead.integration.vllm.live import flush_worker
        return flush_worker(bool(reset))

    def lighthead_pilot_capture(self,m,steps):
        import torch
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
        from vllm.distributed import get_tensor_model_parallel_world_size
        global _CAPTURE
        if get_tensor_model_parallel_world_size()!=1:raise RuntimeError('pilot is TP1 only')
        if _CAPTURE is None:
            old=GPUModelRunner.sample
            _CAPTURE=dict(old=old,batches={},runner=None,target=None)
            @functools.wraps(old)
            @torch.inference_mode()
            def sample(runner,hidden_states,input_batch,grammar_output):
                cap=_CAPTURE;ib=input_batch
                if cap is not None and cap['target'] is not None and not torch.cuda.is_current_stream_capturing():
                    target=cap['target'];xs=cap['batches'][target]
                    if (len(xs)<cap['steps'] and hidden_states.ndim==2 and grammar_output is None
                            and ib.num_draft_tokens==0 and ib.num_reqs==target
                            and ib.logits_indices.numel()==target):
                        if cap['runner'] is not None and cap['runner'] is not runner:
                            raise RuntimeError('pilot capture saw multiple model runners')
                        cap['runner']=runner
                        # Skip the first sampled step (usually prefill).
                        if cap['seen']:xs.append(hidden_states[ib.logits_indices].contiguous().clone())
                        cap['seen']+=1
                return old(runner,hidden_states,ib,grammar_output)
            GPUModelRunner.sample=sample
        if m in _CAPTURE['batches']:raise ValueError('duplicate M capture')
        _CAPTURE.update(target=m,steps=steps,seen=0)
        _CAPTURE['batches'][m]=[]
        return True

    def lighthead_pilot_count(self,m):
        if _CAPTURE is None:raise RuntimeError('no pilot capture')
        return len(_CAPTURE['batches'][m])

    def lighthead_pilot_evaluate(self,settings):
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
        global _CAPTURE
        cap=_CAPTURE
        if cap is None:raise RuntimeError('no pilot capture')
        GPUModelRunner.sample=cap['old'];_CAPTURE=None
        if cap['runner'] is None or any(len(xs)!=settings['steps_per_shape'] for xs in cap['batches'].values()):
            raise RuntimeError('incomplete real hidden-state capture')
        return evaluate(cap['runner'],cap['batches'],settings)


def evaluate(runner,batches,a):
    import torch
    import torch.nn.functional as F
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from lighthead.integration.vllm.contract import (model_class_issue,head_model,validate_config,
        model_state_ok,projection_issues,GEMMA4_TYPES)
    from lighthead.integration.public_runtime import final_norm,capacities
    from lighthead.integration.vllm.softcap import Softcap16
    from lighthead.core.metadata.memory import MetadataMemoryGuard
    from lighthead.native.lt_backend.head import NativeRescoreHead
    from lighthead.data.channel_layout.prepare import build
    from lighthead.bounds.bf16 import weight_domain_ok

    class PilotHead(NativeRescoreHead):
        # Pilot-only seed GEMM: actual weights and dtype, but no Native Lt
        # descriptor qualification. The normal runtime keeps its own contract.
        def native_linear(self,x,w):
            return F.linear(x,w)

    with torch.inference_mode():
        started=time.perf_counter()
        mc=runner.model_config;hf=mc.hf_config
        issue=model_class_issue(runner.model,hf,performance=True)
        if issue or not model_state_ok(runner.model_state,hf,performance=True):
            raise RuntimeError('unsupported pilot model/state: '+str(issue))
        model=head_model(runner.model,hf,performance=True);n,d=validate_config(hf.to_dict(),performance=True)
        lm=model.lm_head;lp=model.logits_processor;w=lm.weight
        softcap=None;raw_projection=runner.model_state.compute_sample_logits
        if getattr(lp,'soft_cap',None) is not None:
            if not isinstance(lp,LogitsProcessor):raise RuntimeError('unsupported pilot softcap')
            softcap=Softcap16(lp.soft_cap,w.device,w.dtype)
            raw_projection=lambda x:lp._get_logits(x,lm,None)
        issues=projection_issues(model,hf,lm,lp,shape=(n,d),vocab=n,tp=1,model_dtype=mc.dtype,
            allowed_dtypes=(torch.float16,torch.bfloat16),quant_methods=(UnquantizedEmbeddingMethod,UnquantizedLinearMethod),
            allow_softcap=softcap is not None,performance=True)
        if issues:raise RuntimeError('unsupported pilot head: '+'; '.join(issues))
        if w.dtype==torch.bfloat16 and not weight_domain_ok(w):
            raise RuntimeError('pilot BF16 weight outside arithmetic domain')
        # One native raw projection per real captured batch. True top-score
        # rows form a census stratum; the random complement estimates the tail.
        records=[];forced=torch.zeros(n,device=w.device,dtype=torch.bool)
        for m,xs in sorted(batches.items()):
            caps,capacity=capacities(m,a['seed_count'],a['sample_k'],1)
            for j,x in enumerate(xs):
                raw=raw_projection(x)
                if raw.shape!=(m,n) or raw.dtype!=w.dtype or not bool(torch.isfinite(raw).all()):
                    raise RuntimeError('pilot raw projection contract')
                raw=raw.contiguous()
                # Orthogonal check that the loaded Head really is the native
                # projection assumed by the pilot; no class-name allowlist.
                if j==0:
                    expected=F.linear(x,w)
                    full=runner.model_state.compute_sample_logits(x) if softcap is not None else raw
                    capped_expected=softcap.transform(expected) if softcap is not None else expected
                    if not torch.equal(raw,expected) or not torch.equal(full,capped_expected):
                        raise RuntimeError('pilot actual model projection unsupported')
                top=raw.topk(min(n,a['seed_panel_k']),dim=1).indices
                forced[top.flatten()]=True
                capped=softcap.transform(raw) if softcap is not None else raw
                required=capped>=capped.topk(a['sample_k'],dim=1).values[:,-1:]
                forced|=required.any(dim=0)
                records.append(dict(m=m,batch=j,x=x,raw=raw,required=required,seed_cap=min(caps),capacity=capacity))
        forced_ids=forced.nonzero().flatten().cpu()
        f=len(forced_ids)
        if f>a['max_forced_vocab']:raise RuntimeError(f'pilot exact top-score stratum {f} exceeds --max-forced-vocab; increase limit or reduce pilot batches')
        rest=(~forced).nonzero().flatten().cpu()
        # Pad with genuine uniform complement rows so the Humming panel stays
        # aligned. Forced rows and random rows remain separately identifiable.
        r=min(len(rest),math.ceil((f+min(a['sample_vocab'],len(rest)))/128)*128-f)
        if (f+r)%128 or f+r<a['seed_count']:raise RuntimeError('pilot panel alignment')
        g=torch.Generator().manual_seed(a['seed'])
        random_ids=rest[torch.randperm(len(rest),generator=g)[:r]]
        panel=torch.cat((forced_ids,random_ids)).to(w.device)
        ws=w.index_select(0,panel).contiguous()
        # Use only the uniform complement to estimate channel-ranking scores.
        # The actual residual diagonal in the sampled head is still fitted
        # on the whole panel and can differ from the full-vocabulary fit.
        norm=final_norm(model,hf,performance=True).detach().flatten().cpu()
        guard=MetadataMemoryGuard(w.device)
        asset=build(ws[f:] if r else ws,dict(n=len(ws),k=d,vocab=len(ws),dtype=str(w.dtype)),
                    norm,[],[],128,256,42)
        for rec in records:
            rec['raw_panel']=rec['raw'].index_select(1,panel)
            rec['required_panel']=rec['required'].index_select(1,panel)
            rec['true_kth']=rec['raw'].topk(a['sample_k'],dim=1).values[:,-1]
            if not torch.equal(rec['required_panel'].sum(1),rec['required'].sum(1)):
                raise RuntimeError('pilot failed to include every required top-k row')
            del rec['raw'],rec['required']
        guard.checkpoint('pilot panel ready',force=True,report=True)
        rows=[];fit_seconds={}
        print(f'[coarse pilot] vocab={n}, forced={f}, random={r}, hidden rows={sum(m*len(xs) for m,xs in batches.items())}',flush=True)
        for bits in a['bits']:
            name='int8_direct' if bits==8 else f'progressive_int{bits}'
            print(f'[coarse pilot] fitting {name} on {len(ws)} rows',flush=True)
            t=time.perf_counter()
            h=PilotHead(ws,asset,name,256,9,3,512,'humming',pipeline='optimized',
                        warps=4,seed_backend='hierarchical',memory_guard=guard)
            h.sample_k=a['sample_k'];h.softcap=softcap
            torch.cuda.synchronize(w.device)
            fit_seconds[name]=time.perf_counter()-t
            for rec in records:
                m=rec['m'];raw=rec['raw_panel'].float()
                state=h.candidates(rec['x'],rec['seed_cap'],a['seed_count'],snapshots=True)
                seeds=state['seed_mask'];threshold=state['threshold'][:,None]
                slack=(rec['true_kth'].float()-raw.gather(1,state['seed'].long()).topk(a['sample_k'],dim=1).values[:,-1]).clamp_min(0).mean().item()
                stages=state['stages'];expected=1 if bits==8 else 4
                if len(stages)!=expected:raise RuntimeError('pilot snapshot stage count mismatch')
                estimates=[]
                for depth,(lo,hi,count) in enumerate(stages):
                    mask=(hi>=threshold)|seeds
                    nonseed=mask&~seeds
                    missing=int((rec['required_panel']&~mask).any(1).sum().item())
                    interval_bad=int(((raw<lo)|(raw>hi)|~torch.isfinite(lo)|~torch.isfinite(hi)|(lo>hi)).any(1).sum().item())
                    counts_ok=bool(torch.equal(nonseed.sum(1),count.to(torch.int64)))
                    union=mask.any(0)
                    point,upper=estimate_count(int(union[:f].sum().item()),int(union[f:].sum().item()),f,r,n)
                    # Linear estimate of total per-query nonseed visits.
                    total=float(nonseed[:,:f].sum().item())
                    if r:total+=float(nonseed[:,f:].sum().item())*(n-f)/r
                    estimates.append(total)
                    if bits!=8 and depth==0:continue
                    cost=cost_score(bits,n,m,a['seed_count'],estimates[:depth],point,upper,
                                    rec['capacity'],refine_multiplier=a['refine_multiplier'],
                                    uncertain_penalty=a['uncertain_penalty'])
                    rows.append(dict(bits=bits,refinements=depth,m=m,batch=rec['batch'],
                        valid=bool(state['ok'].item()) and counts_ok and missing==0 and interval_bad==0,
                        initial_nonseed=estimates[0]/m,terminal_nonseed=total/m,
                        union_estimate=point,union_upper=upper,capacity=rec['capacity'],
                        panel_union=int(union.sum().item()),seed_slack=slack,
                        missing_required_rows=missing,interval_bad_rows=interval_bad,counts_ok=counts_ok,**cost))
                del state,stages,lo,hi,count,mask,nonseed,union,seeds,threshold
            del h
            guard.checkpoint('pilot variant released',force=True,report=True)
        summary,ranking=rank_rows(rows,sorted(batches))
        return dict(rows=rows,summary=summary,ranking=ranking,fit_seconds=fit_seconds,
                    evaluation_seconds=time.perf_counter()-started,vocab=n,forced_vocab=f,random_vocab=r,
                    hidden_rows=sum(m*len(xs) for m,xs in batches.items()),
                    capture_batches={str(m):len(xs) for m,xs in batches.items()},
                    gpu=torch.cuda.get_device_name(w.device),dtype=str(w.dtype))


def parser():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--model',required=True);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--dtype',choices=['auto','half','bfloat16'],default='auto')
    p.add_argument('--trust-remote-code',action='store_true',help='Allow trusted checkpoint Python code')
    p.add_argument('--batch-sizes',type=int,nargs='+',default=[1,16])
    p.add_argument('--bits',type=int,nargs='+',choices=[5,6,7,8],default=[5,6,7,8])
    p.add_argument('--steps-per-shape',type=int,default=4)
    p.add_argument('--sample-vocab',type=int,default=8192)
    p.add_argument('--seed-panel-k',type=int,default=64)
    p.add_argument('--max-forced-vocab',type=int,default=16384)
    p.add_argument('--refine-multiplier',type=float,default=8.)
    p.add_argument('--uncertain-penalty',type=float,default=.25)
    p.add_argument('--sample-k',type=int,default=20);p.add_argument('--seed-count',type=int,default=32)
    p.add_argument('--top-p',type=float,default=.95);p.add_argument('--temperature',type=float,default=.6)
    p.add_argument('--seed',type=int,default=1270000);p.add_argument('--input-len',type=int,default=128)
    p.add_argument('--max-model-len',type=int,default=1024);p.add_argument('--prompts',type=Path)
    p.add_argument('--linear-backend',choices=['auto','marlin','humming'],default='auto')
    p.add_argument('--gpu-memory-utilization',type=float,default=.6)
    p.add_argument('--kv-cache-memory-bytes',type=int,default=4294967296)
    p.add_argument('--assume-rn',action='store_true')
    return p


def main(argv=None):
    p=parser();a=p.parse_args(argv)
    from lighthead.integration.bootstrap import rn_assumptions_accepted
    if not (a.assume_rn or rn_assumptions_accepted()):p.error('explicit --assume-rn required')
    a.batch_sizes=sorted(set(a.batch_sizes));a.bits=sorted(set(a.bits))
    if not (1<=min(a.batch_sizes)<=max(a.batch_sizes)<=64
            and 1<=a.sample_k<=a.seed_count<=min(256,a.seed_panel_k)
            and max(a.batch_sizes)*a.seed_count<=2048
            and 1<=a.steps_per_shape<=32 and 128<=a.sample_vocab<=65536
            and a.max_forced_vocab>=a.seed_panel_k and a.seed>=0
            and 1<=a.input_len and a.input_len+a.steps_per_shape+2<=a.max_model_len
            and 0<a.top_p<=1 and 2.**-20<=a.temperature<=2.**20
            and math.isfinite(a.refine_multiplier) and a.refine_multiplier>=0
            and 0<=a.uncertain_penalty<=1):p.error('invalid pilot settings')
    root=a.out.resolve()
    if root.exists():p.error(f'output directory already exists: {root}')
    from lighthead.integration.vllm.contract import resolve_evaluation_model
    from lighthead.integration.vllm.workload import bank_tokens
    from lighthead.integration.public_runtime import VERIFICATION_ENV
    from lighthead.integration.vllm.offline import engine_args
    a.model,config=resolve_evaluation_model(a.model,performance=True)
    from lighthead.integration.defaults import resolve_dtype
    a.dtype=resolve_dtype(a.dtype,config)
    a.random_input=False;a.concurrency=max(a.batch_sizes);a.output_len=a.steps_per_shape+2
    settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    root.mkdir(parents=True,exist_ok=False);write(root/'pilot_config.json',settings)
    # Use a clean stock diagnostic engine, same precision/sampler settings
    # as benchmark_speed, with no LightHead metadata or graphs allocated.
    for k in list(os.environ):
        if (k.startswith(('LIGHTHEAD_','HS')) and k!='LIGHTHEAD_CACHE_DIR') or k in (
                'VLLM_BATCH_INVARIANT','VLLM_USE_V2_MODEL_RUNNER','VLLM_HUMMING_INPUT_QUANT_CONFIG'):
            os.environ.pop(k,None)
    os.environ.update(VERIFICATION_ENV,USE_LIGHTHEAD='1',LIGHTHEAD_ENABLED='1',VLLM_PLUGINS='lighthead',
        LIGHTHEAD_DEV_DIAGNOSTICS_DIR=str(root),LIGHTHEAD_DEV_REFERENCE='1',LIGHTHEAD_MAX_M=str(a.concurrency),
        LIGHTHEAD_TOP_K=str(a.sample_k),LIGHTHEAD_SEED_COUNT=str(a.seed_count),LIGHTHEAD_TOP_P=str(a.top_p),
        LIGHTHEAD_TEMPERATURE=str(a.temperature),LIGHTHEAD_MODE='performance',
        VLLM_WORKER_MULTIPROC_METHOD='spawn',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    if a.dtype=='bfloat16':os.environ['LIGHTHEAD_EXPERIMENTAL_BF16']='1'
    import torch
    if torch.cuda.device_count()!=1:
        raise RuntimeError(f'pilot requires exactly one visible GPU; found {torch.cuda.device_count()}, set CUDA_VISIBLE_DEVICES=0')
    from vllm import LLM,SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    kw=engine_args(settings,1)
    fields=EngineArgs.__dataclass_fields__
    if 'language_model_only' not in fields:kw.pop('language_model_only',None)
    if not {'worker_extension_cls','enable_batch_sharded_sampling'}<=fields.keys():raise RuntimeError('unsupported vLLM EngineArgs')
    kw.update(worker_extension_cls=EXTENSION_CLASS,enable_batch_sharded_sampling=False)
    if 'enable_flashinfer_autotune' in fields:kw['enable_flashinfer_autotune']=False
    elif 'disable_flashinfer_autotune' in fields:kw['disable_flashinfer_autotune']=True
    write(root/'engine_args.json',kw)
    started=time.perf_counter();llm=LLM(**kw)
    def rpc(method,*args,timeout=120):
        reply=llm.collective_rpc(method,timeout=timeout,args=args)
        if len(reply)!=1:raise RuntimeError('pilot expected one worker reply')
        return reply[0]
    if rpc('lighthead_tp1_flush_diagnostics',False).get('mode')!='stock':
        raise RuntimeError('pilot requires confirmed stock diagnostic engine')
    bank=bank_tokens(a,config,sum(a.batch_sizes));offset=0
    for m in a.batch_sizes:
        rpc('lighthead_pilot_capture',m,a.steps_per_shape)
        params=[SamplingParams(n=1,temperature=a.temperature,top_k=a.sample_k,top_p=a.top_p,
            min_p=0.,seed=a.seed+offset+j,max_tokens=a.output_len,ignore_eos=True) for j in range(m)]
        llm.generate([dict(prompt_token_ids=x) for x in bank[offset:offset+m]],params,use_tqdm=False)
        got=rpc('lighthead_pilot_count',m)
        print(f'[coarse pilot] captured M={m}: {got}/{a.steps_per_shape} batches',flush=True)
        if got!=a.steps_per_shape:raise RuntimeError('pilot full-M capture incomplete; check scheduler and token budget')
        offset+=m
    result=rpc('lighthead_pilot_evaluate',settings,timeout=3600)
    csvwrite(root/'pilot_batches.csv',result.pop('rows'))
    csvwrite(root/'pilot_summary.csv',result.pop('summary'))
    result.update(total_seconds=time.perf_counter()-started,settings=settings,
        note='Estimated cost only. No speed or exactness guarantee; verify the suggested variant in benchmark_speed and verify_same_state.')
    write(root/'recommendation.json',result)
    best=result['ranking']['best']
    if best is None:
        print('[coarse pilot] no valid recommendation; see pilot_batches.csv',flush=True)
        return 2
    if best['score']>=1.:
        print('[coarse pilot] score >= dense proxy; no predicted head gain, benchmark before adopting',flush=True)
    print('[coarse pilot] recommended benchmark arguments: '+' '.join(best['benchmark_args']),flush=True)
    print(f'[coarse pilot] details: {root}/pilot_summary.csv',flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
