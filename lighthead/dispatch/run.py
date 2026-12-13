"""Compare conditional graph structures on captured rows; freeze choice before holdout."""
import argparse,os,statistics,gc
from pathlib import Path
from lighthead.utils.common import write,csvwrite,sha,gpu_snapshot
from lighthead.tuning.search import split_indices
from lighthead.tuning.runtime import load_plan,bind,startup_check,plan_digest
from .policy import options,select,make_path,settings,node_count,SCHEMA

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('model','asset','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--capture',type=Path);p.add_argument('--synthetic',action='store_true');p.add_argument('--batch-sizes',type=int,nargs='+',default=[1,2,4,8,16]);p.add_argument('--train-batches',type=int,default=24);p.add_argument('--holdout-batches',type=int,default=64);p.add_argument('--iters',type=int,default=16);p.add_argument('--rounds',type=int,default=3);p.add_argument('--min-gain',type=float,default=.01);p.add_argument('--seed',type=int,default=1330000);p.add_argument('--probes',type=int,default=8);p.add_argument('--seed-count',type=int,default=32);p.add_argument('--sample-k',type=int,default=20);p.add_argument('--top-p',type=float,default=.95);p.add_argument('--temperature',type=float,default=.6);p.add_argument('--fp64-gumbel',action='store_true');p.add_argument('--policy',choices=['qualified','interval'],default='qualified');p.add_argument('--variant',default='progressive_int5');p.add_argument('--bound-group',type=int,default=256);p.add_argument('--ctas',type=int,default=512);p.add_argument('--warps',type=int,default=4);p.add_argument('--pipeline',choices=['optimized','split'],default='optimized');p.add_argument('--seed-backend',choices=['hierarchical','torch'],default='hierarchical');p.add_argument('--lt-full-algos',type=int,default=32);p.add_argument('--lt-workspace-mib',type=int,default=4);p.add_argument('--assume-native-rn',action='store_true');p.add_argument('--assume-humming-rn',action='store_true')
    p.add_argument('--tuning-plan',type=Path,help='optional Humming autotune plan; default uses Humming heuristics')
    p.add_argument("--dispatch-search",action=argparse.BooleanOptionalAction,default=True,help="search graph capacities; off checks a single conservative qualified capacity")
    a=p.parse_args()
    if not (a.assume_native_rn and a.assume_humming_rn):p.error('grouped directed bounds conditional RN assumptions required')
    if bool(a.capture)==a.synthetic:p.error('choose --capture or --synthetic')
    if not all(1<=m<=16 for m in a.batch_sizes) or min(a.train_batches,a.holdout_batches,a.iters,a.rounds,a.probes)<1 or not 0<=a.min_gain<1 or not 1<=a.sample_k<=a.seed_count<=256:p.error('invalid parameters')
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',VLLM_MARLIN_USE_ATOMIC_ADD='0',VLLM_USE_FLASHINFER_SAMPLER='0',LIGHTHEAD_FORCE_PYTORCH_SAMPLER='1');os.environ.pop('VLLM_BATCH_INVARIANT',None)
    import torch
    import torch.nn.functional as F
    from lighthead.native.lt_backend.native import open_library,qualify
    from lighthead.native.lt_backend.head import NativeRescoreHead
    from .path import probe_pad
    from lighthead.native.lt_backend.gate import geometry,validated_caps
    from lighthead.sampling.sampler import BatchSampler
    from lighthead.native.qualification_tools.dispatch import bits_bad
    from lighthead.bounds.directed.audit import audit_list
    from lighthead.data.weights.prepare import load_model
    if not torch.cuda.is_available():p.error('CUDA required')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    if hasattr(torch.backends.cuda.matmul,'allow_fp16_accumulation'):torch.backends.cuda.matmul.allow_fp16_accumulation=False
    a.out.mkdir(parents=True,exist_ok=False)
    manifest=dict(complete=False,settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},gpu=gpu_snapshot());write(a.out/'manifest.json',manifest)
    pairs=[];results={}
    def bench(g):
        us=[]
        for _ in range(a.rounds):
            e0=torch.cuda.Event(enable_timing=True);e1=torch.cuda.Event(enable_timing=True);e0.record()
            for _ in range(a.iters):g.replay()
            e1.record();e1.synchronize();us.append(e0.elapsed_time(e1)*1000/a.iters)
        return statistics.median(us)
    def audit(path,ref,native):
        st=path.state;mask=path.mask();route=int(path.route.item());out=path.head_output();take=mask if route else torch.ones_like(mask);z=ref.float();seed=ref.gather(1,st['seed']);kth=ref.topk(a.sample_k,dim=1).values[:,-1:]
        return dict(token_bad=int((path.sampler.token!=native.token).sum().item()),filter_bad=int((path.sampler.materialize(path.keys).contiguous().view(torch.int32)!=native.filtered.contiguous().view(torch.int32)).sum().item()),head_bad=bits_bad(out[take].contiguous(),ref[take].contiguous()),bound_bad=int(((z<st['lower'])|(z>st['upper'])|~torch.isfinite(st['lower'])|~torch.isfinite(st['upper'])).sum().item()),seed_bad=bits_bad(st['seed_values'].half().contiguous(),seed.contiguous()),seed_bound_bad=int(((seed.float()<st['seed_lower'])|(seed.float()>st['seed_upper'])|~torch.isfinite(st['seed_lower'])|~torch.isfinite(st['seed_upper'])).sum().item()),threshold_bad=int(((st['threshold']>kth.flatten().float())|~torch.isfinite(st['threshold'])).sum().item()),list_bad=audit_list(st),missing=int(((ref>=kth)&~mask).sum().item()) if route else 0,route_bad=int(route not in (0,1) or (route==1 and int(path.bad.item())!=0) or int(path.sampler.route.item()) not in range(5)))
    with torch.inference_mode():
        if a.capture:
            from lighthead.data.captures.data import load
            a.device='cuda';a.limit=2*max(a.batch_sizes)*max(a.train_batches,a.holdout_batches);asset,w,hs,_,_=load(a)
        else:
            w,wm=load_model(a.model);asset=torch.load(a.asset,map_location='cpu',weights_only=True)
            if not asset.get('data_free') or any(asset['meta'][k]!=wm[k] for k in ('n','k','vocab','sha256_fp16')):raise RuntimeError('asset mismatch')
            w=w[:wm['vocab']];gen=torch.Generator().manual_seed(a.seed);hs=(torch.randn((2*max(a.batch_sizes)*max(a.train_batches,a.holdout_batches),w.shape[1]),generator=gen)*.125).half()
        if not bool(torch.isfinite(hs).all()):raise RuntimeError('nonfinite capture')
        n,d=w.shape;head=NativeRescoreHead(w,asset,a.variant,a.bound_group,9,3,a.ctas,'humming',pipeline=a.pipeline,warps=a.warps,seed_backend=a.seed_backend);head.sample_k=a.sample_k
        tuning_sha=plan_digest(a.tuning_plan);asset_sha=sha(a.asset)
        configs=load_plan(a.tuning_plan,head,asset_sha,a.variant,sorted(set(a.batch_sizes)))
        startup_check(head,configs);bind(head,configs)
        source='captured_rows_regrouped' if a.capture else 'synthetic';manifest.update(source=source,input_rows=len(hs),tuning_sha=tuning_sha,asset_sha=asset_sha);write(a.out/'manifest.json',manifest)
        F.linear(torch.zeros((1,d),device=w.device,dtype=w.dtype),w);torch.cuda.synchronize();lib=open_library(a.out/'lt_build');grid=geometry(n,a.sample_k,a.seed_count,max(a.batch_sizes))
        for m in sorted(set(a.batch_sizes)):
            train,hold=split_indices(len(hs),m,a.train_batches,a.holdout_batches);x=hs[train[0]].to(w.device).contiguous()
            print(f'[dispatch] M={m} train={len(train)} holdout={len(hold)}',flush=True)
            b,q=qualify(lib,w,m,grid,a.seed_count,a.probes,lambda x:F.linear(x,w),a.lt_workspace_mib*1024**2,a.lt_full_algos);head.bind_native(b)
            caps=validated_caps(q,m,grid,a.seed_count,'all');active=caps
            choices=options(caps,active) if a.dispatch_search else [dict(mode="fixed_capacity",caps=[next((c for c in active if c>=max(192,64*m)),active[-1])])];probe_pad(m,sorted({c for z in choices for c in z["caps"]}),n,w.device);write(a.out/f'qualification_m{m}.json',dict(qualification=q,enabled=active,choices=choices))
            native=BatchSampler(m,n,max(grid),w.device,a.sample_k,a.top_p,a.temperature,a.fp64_gumbel)
            paths={}
            # Capture one graph per choice. All reuse the exact same qualified Humming and Lt backends.
            for idx,c in enumerate(choices):
                print(f'[dispatch] capture M={m} index={idx} {c}',flush=True)
                paths[idx]=make_path(c['mode'],head,x,caps,a.seed_count,a.policy,'legacy',a.top_p,a.temperature,a.fp64_gumbel,enabled=c['caps'])
            def inputs(ix,i,phase):
                xx=hs[ix].to(w.device).contiguous();seeds=torch.arange(m,device=w.device,dtype=torch.int64)+a.seed+(i+1)*1009+(100000 if phase=='holdout' else 0);pos=torch.arange(m,device=w.device,dtype=torch.int64)+(i+1)*17
                native.seeds.copy_(seeds);native.pos.copy_(pos);ref=F.linear(xx,w);native.native(ref)
                return xx,seeds,pos,ref
            def evaluate(ids,selected,phase):
                timings={idx:[] for idx in selected};fast={idx:[] for idx in selected}
                for i,ix in enumerate(ids):
                    xx,seeds,pos,ref=inputs(ix,i,phase)
                    # Rotate and reverse timing order to reduce systematic clock bias.
                    order=list(selected);shift=i%len(order);order=order[shift:]+order[:shift]
                    if i%2:order.reverse()
                    for idx in order:
                        path=selected[idx];path.run(xx,seeds,pos);bad=audit(path,ref,native);route=int(path.sampler.route.item());cap=int(path.used_capacity[0].item());union=int(path.packed_count.item())
                        if not any(bad.values()):
                            us=bench(path.graph);bad=audit(path,ref,native);bad['replay_state_bad']=int((route,cap,union)!=(int(path.sampler.route.item()),int(path.used_capacity[0].item()),int(path.packed_count.item())))
                        else:us=None
                        c=choices[idx]
                        pairs.append(dict(m=m,phase=phase,batch=i,index=idx,mode=c['mode'],caps=str(c['caps']),conditional_nodes=node_count(c['mode'],c['caps']),plain_us=us,route=route,capacity=cap,union=union,audit_bad=sum(bad.values()),audit_detail=str(bad) if any(bad.values()) else ''))
                        if any(bad.values()):
                            csvwrite(a.out/'steps.csv',pairs);torch.save(dict(hidden=xx.cpu(),stock=ref.cpu(),seeds=seeds.cpu(),pos=pos.cpu(),stats=bad,index=idx,phase=phase),a.out/f'mismatch_m{m}_{phase}_i{idx}.pt');raise RuntimeError(f'M={m} {phase} {idx=} {bad}; no plan published')
                        timings[idx].append(us)
                        if route==0:fast[idx].append(i)
                    if i%8==0 or i==len(ids)-1:csvwrite(a.out/'steps.csv',pairs)
                return {k:statistics.mean(v) for k,v in timings.items()},fast
            def force_check(idx,ix,i,phase):
                xx,seeds,pos,ref=inputs(ix,i,phase);path=paths[idx]
                for label in ('head','sampler'):
                    path.force.fill_(label=='head');path.sampler.force.fill_(label=='sampler')
                    try:
                        path.run(xx,seeds,pos);bad=audit(path,ref,native);route=int(path.sampler.route.item())
                        if any(bad.values()) or (label=='head' and route!=3) or (label=='sampler' and (route not in (1,2) or int(path.route.item())!=1)):
                            torch.save(dict(hidden=xx.cpu(),stock=ref.cpu(),seeds=seeds.cpu(),pos=pos.cpu(),stats=bad,index=idx,route=route,forced=label),a.out/f'mismatch_m{m}_{phase}_i{idx}_{label}.pt');raise RuntimeError(f'forced fallback failed M={m} index={idx} {label} {route=} {bad}')
                    finally:path.force.zero_();path.sampler.force.zero_()
            tt,tf=evaluate(train,paths,'train')
            for idx,fast_indices in tf.items():
                if fast_indices:
                    i=fast_indices[0];force_check(idx,train[i],i,'train')
            rank={k:v for k,v in tt.items() if tf[k] or k==0};winner=select(rank,a.min_gain)
            write(a.out/f'selected_m{m}.json',dict(index=winner,choice=choices[winner],train_us=tt,train_fast={k:len(v) for k,v in tf.items()}))
            selected={i:paths[i] for i in dict.fromkeys((0,winner))}
            ht,hf=evaluate(hold,selected,'holdout')
            # Holdout is a gate, not a new search. Revert to the baseline if the
            # frozen choice regresses or has no successful fast row.
            proposed=winner
            if not hf[winner] or ht[winner]>ht[0]:winner=0
            if not hf[winner]:raise RuntimeError(f'no fast heldout row M={m}; cannot verify candidate fallback')
            for idx in dict.fromkeys((0,proposed,winner)):
                if hf[idx]:
                    i=hf[idx][0];force_check(idx,hold[i],i,'holdout')
            results[str(m)]=dict(choice=choices[winner],index=winner,proposed=proposed,native=caps,baseline=choices[0],train_batches=len(train),holdout_batches=len(hold),train_us=tt,train_fast={k:len(v) for k,v in tf.items()},holdout_baseline_us=ht[0],holdout_selected_us=ht[winner],holdout_proposed_us=ht[proposed],holdout_fast=len(hf[winner]),holdout_baseline_fast=len(hf[0]),audit_bad=0,forced_fallback_ok=True)
            print('[dispatch] selected',m,results[str(m)],flush=True);write(a.out/'partial.json',results)
            del selected,paths,native;gc.collect();torch.cuda.synchronize();head._native_by_m.pop(m);b.close();torch.cuda.empty_cache()
        from lighthead.hardware import signature
        plan=dict(hardware=signature(),schema=SCHEMA,complete=True,source=source,tuning_sha=tuning_sha,asset_sha=asset_sha,settings=settings(a),fp64_gumbel=a.fp64_gumbel,shapes=results,note='Performance plan only; fresh live qualification and same-state live audit required. Existing conditional RN assumptions unchanged.')
        write(a.out/'dispatch_plan.json',plan);manifest.update(complete=True,shapes=results,gpu_after=gpu_snapshot());write(a.out/'manifest.json',manifest)
    from .report import summarize
    summarize(a.out)
if __name__=='__main__':main()
