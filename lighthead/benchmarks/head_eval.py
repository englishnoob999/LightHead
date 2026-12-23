"""One method, one task and one batch size per process; speed and accuracy are separate.
The measured operation is head+top-k or head+sampling, not the full transformer.
"""
import argparse, json, os, statistics, sys
from pathlib import Path
from lighthead.utils.common import write, csvwrite, sha, quantile

TASKS = {'stock': ('topk','greedy','filtered','categorical'),
         'lighthead': ('topk','greedy','filtered'), 'qrita': ('filtered',),
         'flashsampling': ('greedy','categorical')}


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','asset','capture','out'): p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--dispatch-plan',type=Path);p.add_argument('--tuning-plan',type=Path)
    p.add_argument('--method',choices=TASKS,required=True);p.add_argument('--suite',choices=TASKS['stock'],required=True)
    p.add_argument('--metric',choices=['speed','accuracy','all'],default='all')
    p.add_argument('--batch-size',type=int,required=True);p.add_argument('--holdout-batches',type=int,default=64)
    p.add_argument('--sample-k',type=int,default=20);p.add_argument('--temperature',type=float,default=.6);p.add_argument('--top-p',type=float,default=.95)
    p.add_argument('--iters',type=int,default=16);p.add_argument('--rounds',type=int,default=3);p.add_argument('--seed',type=int,default=12345)
    p.add_argument('--categorical-draws',type=int,default=64);p.add_argument('--flashsampling-repo',type=Path,default=Path('third_party/FlashSampling'))
    p.add_argument('--assume-native-rn',action='store_true');p.add_argument('--assume-humming-rn',action='store_true')
    return p


def main():
    p=parser();a=p.parse_args();m=a.batch_size
    if a.suite not in TASKS[a.method]:p.error(f'{a.method} does not implement {a.suite}')
    if not(1<=m<=16 and 1<=a.sample_k<=256 and 0<a.top_p<=1 and a.temperature>0 and min(a.holdout_batches,a.iters,a.rounds,a.categorical_draws)>0):p.error('invalid evaluation geometry')
    if a.method=='qrita' and a.top_p==1:p.error('Qrita comparison expects active top-p')
    if a.method=='lighthead' and not(a.assume_native_rn and a.assume_humming_rn and a.dispatch_plan):p.error('LightHead requires a qualified dispatch plan and explicit RN assumptions')
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',VLLM_MARLIN_USE_ATOMIC_ADD='0');os.environ.pop('VLLM_BATCH_INVARIANT',None)
    import torch
    import torch.nn.functional as F
    from lighthead.hardware import detect, signature
    from lighthead.data.captures.data import load
    from lighthead.tuning.search import split_indices
    from lighthead.native.lt_backend.native import capture,open_library,qualify
    from lighthead.benchmarks.head_compare.paths import head_only_path_class,dense_result
    from lighthead.sampling.sampler import BatchSampler
    from vllm.v1.worker.gpu.sample.gumbel import apply_temperature,gumbel_sample
    hw=detect(a.method=='lighthead');torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    if hasattr(torch.backends.cuda.matmul,'allow_fp16_accumulation'):torch.backends.cuda.matmul.allow_fp16_accumulation=False
    a.out.mkdir(parents=True,exist_ok=False);manifest=dict(complete=False,method=a.method,suite=a.suite,metric=a.metric,m=m,hardware=hw);write(a.out/'manifest.json',manifest)
    timing=a.metric in ('speed','all');accuracy=a.metric in ('accuracy','all')
    with torch.inference_mode():
        a.device='cuda';a.limit=0;asset,w,hs,_,_=load(a);n,d=w.shape;dev=w.device
        _,hold=split_indices(len(hs),m,1,a.holdout_batches);x=hs[hold[0]].to(dev).contiguous();k=a.sample_k;pv=a.top_p;temp=a.temperature;fp64=False
        path=None;backend=None;native=None;g=None;out=None;fmms=None
        if a.method=='lighthead':
            from lighthead.native.lt_backend.head import NativeRescoreHead
            from lighthead.native.lt_backend.gate import geometry,validated_caps
            from lighthead.tuning.runtime import load_plan,bind,startup_check,plan_digest
            from lighthead.dispatch.policy import load_dispatch,make_path
            dp=json.loads(a.dispatch_plan.read_text());s=dp['settings'];manifest['variant']=s['variant'];k=s['sample_k'];pv=s['top_p'];temp=s['temperature'];fp64=dp['fp64_gumbel']
            if k!=a.sample_k or abs(pv-a.top_p)>1e-6 or abs(temp-a.temperature)>1e-6:raise RuntimeError('sampler settings differ from dispatch plan')
            choice=load_dispatch(a.dispatch_plan,plan_digest(a.tuning_plan),sha(a.asset),s,[m],hardware=signature())[str(m)]
            h=NativeRescoreHead(w,asset,s['variant'],s['bound_group'],9,3,s['ctas'],'humming',pipeline=s['pipeline'],warps=s['warps'],seed_backend=s['seed_backend']);h.sample_k=k
            plans=load_plan(a.tuning_plan,h,sha(a.asset),s['variant'],[m]);startup_check(h,plans);bind(h,plans)
            F.linear(x,w);torch.cuda.synchronize();lib=open_library(a.out/'native_build');grid=geometry(n,k,s['seed_count'],m)
            backend,qualification=qualify(lib,w,m,grid,s['seed_count'],8,lambda y:F.linear(y,w),s['lt_workspace_mib']*1024**2,s['lt_full_algos']);h.bind_native(backend)
            caps=validated_caps(qualification,m,grid,s['seed_count'],'all');write(a.out/'native_qualification.json',qualification)
            if not set(choice['caps'])<=set(caps):raise RuntimeError('dispatch capacities failed fresh native qualification')
            if a.suite in ('topk','greedy'):
                # The top-k-only adapter is single-capacity. If runtime uses a dynamic
                # policy, use its largest qualified capacity and label it explicitly.
                cap=max(choice['caps']);manifest['head_capacity']=cap;manifest['head_dispatch']='fixed_capacity_adapter';manifest['runtime_dispatch']=choice
                path=head_only_path_class()(h,x,caps,s['seed_count'],s['policy'],'legacy',pv,temp,fp64,enabled=[cap],outk=k if a.suite=='topk' else 1)
                g=path.graph
            else:
                path=make_path(choice['mode'],h,x,caps,s['seed_count'],s['policy'],'legacy',pv,temp,fp64,enabled=choice['caps']);g=path.graph
                manifest['runtime_dispatch']=choice
        elif a.method=='flashsampling':
            import inspect
            repo=a.flashsampling_repo.resolve();source=repo/'src/fused_mm_sampling/core.py'
            if not source.is_file():raise FileNotFoundError('FlashSampling upstream missing; run scripts/fetch_flashsampling.sh')
            sys.path.insert(0,str(repo/'src'));from fused_mm_sampling.core import fused_mm_sample_triton as fmms
            if Path(inspect.getsourcefile(inspect.unwrap(fmms))).resolve()!=source:raise RuntimeError('unexpected FlashSampling import')
            manifest['upstream_sha256']=sha(source);temperature=torch.tensor(temp,device=dev,dtype=torch.float32)
            g,out=capture(lambda:fmms(weights=w,hidden_states=x,num_samples=1,temperature=temperature,seed=a.seed,greedy_sampling=a.suite=='greedy'),dev)
        elif a.suite in ('topk','greedy'):
            g,out=capture(lambda:dense_result(F.linear(x,w),k if a.suite=='topk' else 1),dev)
        elif a.suite=='filtered':
            native=BatchSampler(m,n,max(64,k),dev,k,pv,temp,fp64)
            if a.method=='qrita':
                from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_triton
                def qrita():
                    z=F.linear(x,w).float();apply_temperature(z,native.mapping,native.temperature)
                    z=apply_top_k_top_p_triton(z,native.K,native.P,has_topp_only_rows=False)
                    tok=gumbel_sample(z,native.mapping,native.temperature,native.seeds,native.pos,apply_temperature=False,is_drafting=False,use_fp64=fp64)
                    return tok,z
                g,out=capture(qrita,dev)
            else:
                def dense_filtered():native.native(F.linear(x,w));return native.token,native.filtered
                g,out=capture(dense_filtered,dev)
        else:
            mapping=torch.arange(m,device=dev,dtype=torch.int32);seeds=torch.arange(m,device=dev,dtype=torch.long)+a.seed;pos=torch.zeros_like(seeds);temps=torch.full((m,),temp,device=dev,dtype=torch.float32)
            g,out=capture(lambda:gumbel_sample(F.linear(x,w).float(),mapping,temps,seeds,pos,apply_temperature=True,is_drafting=False,use_fp64=fp64),dev)
        if accuracy and a.suite=='filtered':reference=BatchSampler(m,n,max(64,k),dev,k,pv,temp,fp64)
        manifest.update(rows=m*len(hold),capture_sha=sha(a.capture/'manifest.json'),sampler=dict(k=k,p=pv,temperature=temp,fp64=fp64));write(a.out/'manifest.json',manifest)
        def set_input(xx,i):
            se=torch.arange(m,device=dev,dtype=torch.long)+a.seed+i*m;po=torch.full_like(se,i)
            x.copy_(xx)
            if path is not None:
                path.x.copy_(xx)
                if a.suite=='filtered':path.sampler.seeds.copy_(se);path.sampler.pos.copy_(po)
            if native is not None:native.seeds.copy_(se);native.pos.copy_(po)
            if path is None and a.method=='stock' and a.suite=='categorical':seeds.copy_(se);pos.copy_(po)
            return se,po
        def bench():
            times=[]
            for _ in range(a.rounds):
                e0=torch.cuda.Event(enable_timing=True);e1=torch.cuda.Event(enable_timing=True);e0.record()
                for _ in range(a.iters):g.replay()
                e1.record();e1.synchronize();times.append(e0.elapsed_time(e1)*1000/a.iters)
            return statistics.median(times)
        rows=[]
        for i,ix in enumerate(hold):
            xx=hs[ix].to(dev).contiguous();se,po=set_input(xx,i);r=dict(m=m,method=a.method,suite=a.suite,batch=i,rows=m)
            if timing:r['mean_us']=bench()
            if accuracy:
                g.replay();ref=F.linear(xx,w)
                if path is not None:
                    st=path.state; r.update(initial_candidates_per_row=float(st['initial'].float().mean().item()),final_candidates_per_row=float(st['mask'].sum(1).float().mean().item()),candidate_union=int(st['mask'].any(0).sum().item()),interval_width_mean=float((st['upper'].float()-st['lower'].float()).mean().item()))
                if a.suite in ('topk','greedy'):
                    gold_v,gold_i=dense_result(ref,k if a.suite=='topk' else 1)
                    if path is not None:
                        v,ids=path.outv,path.outi;obs,_=path.observed(ref);r.update(obs)
                    elif a.method=='flashsampling':
                        ids=out.reshape(m,1).long();v=ref.gather(1,ids)
                    else:v,ids=out
                    r['top1_match']=float((ids[:,0]==gold_i[:,0]).float().mean());r['output_topk_recall']=float((ids[:,:,None]==gold_i[:,None,:]).any(2).float().mean());r['topvalue_bad']=int((v.contiguous().view(torch.int16)!=gold_v.contiguous().view(torch.int16)).sum());r['output_value_bad']=int((v.contiguous().view(torch.int16)!=ref.gather(1,ids.long()).contiguous().view(torch.int16)).sum())
                    if path is not None and any(r.get(z,0) for z in ('bound_bad','cert_missing','head_bit_bad','topvalue_bad','output_value_bad','duplicate_candidates')):raise RuntimeError(f'LightHead reference mismatch: {r}')
                elif a.suite=='filtered':
                    reference.seeds.copy_(se);reference.pos.copy_(po);reference.native(ref)
                    if path is not None:
                        tok=path.sampler.token;filtered=path.sampler.materialize(path.keys);lo=path.state['lower'];hi=path.state['upper'];mask=path.mask();route=int(path.route.item());actual=path.head_output();take=mask if route else torch.ones_like(mask)
                        r['bound_bad']=int(((ref.float()<lo)|(ref.float()>hi)|~torch.isfinite(lo)|~torch.isfinite(hi)).sum());r['head_bit_bad']=int((actual[take].contiguous().view(torch.int16)!=ref[take].contiguous().view(torch.int16)).sum());r['cert_missing']=int(((ref>=ref.topk(k,dim=1).values[:,-1:])&~mask).sum()) if route else 0
                        r['fallback']=int(path.sampler.route.item()!=0)
                    else:tok,filtered=out
                    r['token_bad']=int((tok.reshape(-1)!=reference.token).sum());r['filter_bit_bad']=int((filtered.contiguous().view(torch.int32)!=reference.filtered.contiguous().view(torch.int32)).sum())
                    if path is not None and any(r.get(z,0) for z in ('bound_bad','head_bit_bad','cert_missing','token_bad','filter_bit_bad')):raise RuntimeError(f'LightHead reference mismatch: {r}')
                elif a.suite=='categorical':
                    r['invalid_token_ids']=int(((out<0)|(out>=n)).sum())
                    if i==0:
                        # Different RNGs; only an explicitly finite-sample diagnostic.
                        probs=(ref.float()/temp).softmax(1);target=probs.argmax(1);draws=[]
                        for j in range(a.categorical_draws):
                            if fmms is not None:tok=fmms(weights=w,hidden_states=xx,num_samples=1,temperature=temperature,seed=a.seed+j+1,greedy_sampling=False)
                            else:
                                seeds.fill_(a.seed+j+1);tok=gumbel_sample(ref.float(),mapping,temps,seeds,pos,apply_temperature=True,is_drafting=False,use_fp64=fp64)
                            draws.append(tok.reshape(m)==target)
                        r.update(draws_per_row=a.categorical_draws,empirical_top1_frequency=float(torch.stack(draws).float().mean()),expected_top1_frequency=float(probs.gather(1,target[:,None]).mean()))
            rows.append(r);csvwrite(a.out/'batches.csv',rows)
        result=dict(m=m,method=a.method,suite=a.suite,metric=a.metric,batches=len(rows),rows=m*len(rows))
        if a.method=='lighthead':result['variant']=manifest['variant']
        if timing:result.update(mean_us=statistics.mean(r['mean_us'] for r in rows),p95_us=quantile([r['mean_us'] for r in rows],.95))
        if accuracy:
            for key in set().union(*(r.keys() for r in rows)) - {'m','method','suite','batch','rows','mean_us'}:
                vs=[r[key] for r in rows if key in r];result[key]=sum(vs) if key.endswith('_bad') or key in ('cert_missing','head_values','invalid_token_ids','duplicate_candidates') else statistics.mean(vs)
        csvwrite(a.out/'comparison.csv',[result]);manifest.update(complete=True,result=result);write(a.out/'manifest.json',manifest);print(result,flush=True)
        # Process isolation releases graph/private pools and native handles together.

if __name__=='__main__':main()
