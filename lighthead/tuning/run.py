"""Native W5A16 tuning on train rows; full graph audit on disjoint held-out rows."""
import argparse,os,statistics,time,gc,traceback
from pathlib import Path
from lighthead.utils.common import write,csvwrite,sha,gpu_snapshot
from .search import candidates,split_indices
from .runtime import meta,heuristic,identity,invoke,bind,startup_check,check_config,SCHEMA
from .interval_audit import InitialAudit,clean,CONTRACT

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('model','asset','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--capture',type=Path);p.add_argument('--synthetic',action='store_true');p.add_argument('--batch-sizes',type=int,nargs='+',default=[1,2,4,8,16]);p.add_argument('--train-batches',type=int,default=12);p.add_argument('--holdout-batches',type=int,default=64);p.add_argument('--max-candidates',type=int,default=32);p.add_argument('--shortlist',type=int,default=3);p.add_argument('--iters',type=int,default=16);p.add_argument('--rounds',type=int,default=3);p.add_argument('--min-gain',type=float,default=.01);p.add_argument('--seed',type=int,default=1310000);p.add_argument('--probes',type=int,default=8);p.add_argument('--seed-count',type=int,default=32);p.add_argument('--sample-k',type=int,default=20);p.add_argument('--top-p',type=float,default=.95);p.add_argument('--temperature',type=float,default=.6);p.add_argument('--fp64-gumbel',action='store_true');p.add_argument('--policy',choices=['qualified','interval'],default='qualified');p.add_argument('--variant',default='progressive_int5');p.add_argument('--bound-group',type=int,default=256);p.add_argument('--ctas',type=int,default=512);p.add_argument('--warps',type=int,default=4);p.add_argument('--pipeline',choices=['optimized','split'],default='optimized');p.add_argument('--seed-backend',choices=['hierarchical','torch'],default='hierarchical');p.add_argument('--lt-full-algos',type=int,default=32);p.add_argument('--lt-workspace-mib',type=int,default=4);p.add_argument('--assume-native-rn',action='store_true');p.add_argument('--assume-humming-rn',action='store_true')
    a=p.parse_args()
    if not (a.assume_native_rn and a.assume_humming_rn):p.error('grouped directed bounds conditional RN assumptions required')
    if bool(a.capture)==a.synthetic:p.error('choose --capture or --synthetic')
    if not all(1<=m<=16 for m in a.batch_sizes) or min(a.train_batches,a.holdout_batches,a.max_candidates,a.shortlist,a.iters,a.rounds,a.probes)<1 or not 0<=a.min_gain<1 or not 1<=a.sample_k<=a.seed_count<=256:p.error('invalid parameters')
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',VLLM_MARLIN_USE_ATOMIC_ADD='0',VLLM_USE_FLASHINFER_SAMPLER='0',LIGHTHEAD_FORCE_PYTORCH_SAMPLER='1');os.environ.pop('VLLM_BATCH_INVARIANT',None)
    import torch
    import torch.nn.functional as F
    from lighthead.native.lt_backend.native import open_library,qualify,capture
    from lighthead.native.lt_backend.head import NativeRescoreHead
    from lighthead.native.lt_backend.path import DynamicCapacityPath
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
    rows=[];pairs=[];results={}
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
            a.device='cuda';a.limit=2*max(a.batch_sizes)*max(a.train_batches,a.holdout_batches);asset,w,hs,_,labels=load(a)
        else:
            w,wm=load_model(a.model);asset=torch.load(a.asset,map_location='cpu',weights_only=True)
            if not asset.get('data_free') or any(asset['meta'][k]!=wm[k] for k in ('n','k','vocab','sha256_fp16')):raise RuntimeError('asset mismatch')
            w=w[:wm['vocab']];gen=torch.Generator().manual_seed(a.seed);hs=(torch.randn((2*max(a.batch_sizes)*max(a.train_batches,a.holdout_batches),w.shape[1]),generator=gen)*.125).half()
        if not bool(torch.isfinite(hs).all()):raise RuntimeError('nonfinite capture')
        n,d=w.shape;head=NativeRescoreHead(w,asset,a.variant,a.bound_group,9,3,a.ctas,'humming',pipeline=a.pipeline,warps=a.warps,seed_backend=a.seed_backend);head.sample_k=a.sample_k;layer=head.layers[0];lc=meta(layer)
        ident=identity(head,sha(a.asset),a.variant);source='captured_rows_regrouped' if a.capture else 'synthetic';manifest.update(source=source,input_rows=len(hs),identity=ident);write(a.out/'manifest.json',manifest)
        F.linear(torch.zeros((1,d),device=w.device,dtype=w.dtype),w);torch.cuda.synchronize();lib=open_library(a.out/'lt_build');grid=geometry(n,a.sample_k,a.seed_count,max(a.batch_sizes))
        for m in sorted(set(a.batch_sizes)):
            train,hold=split_indices(len(hs),m,a.train_batches,a.holdout_batches);print(f'[humming tuning] M={m} train={len(train)} holdout={len(hold)}',flush=True)
            base=heuristic(layer,m);configs=[None]+candidates(base,m,lc.shape_n,lc.shape_k,a.max_candidates)
            x=hs[train[0]].to(w.device).contiguous();hp=x.index_select(1,head.perm).contiguous();raw_train=[hs[ix].to(w.device).contiguous() for ix in train]
            # Synthetic stress probes are tuning inputs, not final evaluation.
            rng=torch.Generator(device=w.device).manual_seed(a.seed+m)
            raw_train += [torch.randn(x.shape,device=w.device,dtype=x.dtype,generator=rng)*s for s in (.001,.125,1.)]
            train_x=[xx.index_select(1,head.perm).contiguous() for xx in raw_train]
            stock_refs=[F.linear(xx,w) for xx in raw_train]
            initial_audit=InitialAudit(head,raw_train[0],stock_refs[0])
            refs=[layer(xx).clone() for xx in train_x];torch.cuda.synchronize()
            if not all(bool(torch.isfinite(z).all()) for z in refs):raise RuntimeError('nonfinite baseline approximate outputs')
            ranked=[]
            for idx,c in enumerate(configs):
                start=time.monotonic();r=dict(m=m,index=idx,config=str(c),status='unknown',graph_us='',approx_bad='')
                phase='config'
                try:
                    check_config(layer,m,c)
                    phase='warmup'
                    # Warm up outside capture. Compile/config errors are recorded; CUDA runtime failures abort.
                    y=invoke(layer,hp,c);torch.cuda.synchronize()
                    if y.dtype!=torch.float16 or y.shape!=refs[0].shape:raise ValueError('unexpected Humming output contract')
                    phase='capture';g,y=capture(lambda:invoke(layer,hp,c),w.device)
                    phase='verify'
                    bad=0;bound_bad=0;meta_bad=0;tested=0;diff_max=0.;diff_sum=0.;diff_count=0;stock_max=0.;stock_mean_sum=0.;ratio_max=0.;p99_max=0.
                    for raw,xx,ref,stock_ref in zip(raw_train,train_x,refs,stock_refs):
                        ia=initial_audit;ia.reset(raw,stock_ref)
                        hp.copy_(xx);eager=invoke(layer,hp,c);g.replay()
                        for output in (eager,y):
                            bad+=bits_bad(output,ref)
                            rr=ia.check(output,stats=True);bound_bad+=rr['initial_bound_bad'];meta_bad+=rr['initial_meta_bad'];tested+=rr['tested_values']
                            if clean(rr):
                                diff=(output.float()-ref.float()).abs();diff_max=max(diff_max,float(diff.max()));diff_sum+=float(diff.sum());diff_count+=diff.numel();p99_max=max(p99_max,float(diff.flatten().kthvalue(max(1,(99*diff.numel()+99)//100)).values))
                                stock_max=max(stock_max,rr['stock_abs_max']);stock_mean_sum+=rr['stock_abs_mean']*rr['tested_values'];ratio_max=max(ratio_max,rr['stock_interval_ratio_max'])
                    r.update(approx_bad=bad,approx_tested=2*sum(ref.numel() for ref in refs),initial_bound_bad=bound_bad,initial_meta_bad=meta_bad,initial_tested=tested,approx_abs_max=diff_max,approx_abs_p99_probe_max=p99_max,approx_abs_mean=diff_sum/max(1,diff_count),stock_abs_max=stock_max,stock_abs_mean=stock_mean_sum/max(1,tested),stock_interval_ratio_max=ratio_max)
                    if bound_bad or meta_bad:
                        r['status']='initial_bound_mismatch'
                        if idx==0:raise RuntimeError('baseline failed initial interval audit')
                    else:
                        hp.copy_(train_x[0]);r['graph_us']=bench(g);r['status']='passed';ranked.append((r['graph_us'],idx,c))
                    del g,y
                except Exception as exc:
                    msg=str(exc);r.update(error=repr(exc),exception_type=type(exc).__name__,phase=phase,traceback=traceback.format_exc(),status='rejected',wall_s=time.monotonic()-start);rows.append(r);csvwrite(a.out/'candidates.csv',rows);write(a.out/f'reject_m{m}_i{idx}.json',r);print('[humming tuning] rejected',m,idx,phase,repr(exc),flush=True)
                    # Do not continue after an unknown launch or capture failure; CUDA may be poisoned.
                    # Only explicit native configuration / JIT validation errors before GPU work are recoverable.
                    if idx==0 or phase not in ('warmup','config') or not isinstance(exc,(AssertionError,ValueError)) or any(z in msg.lower() for z in ('cuda error','illegal memory','launch failure','capture','device-side','out of memory')):raise
                    continue
                r['wall_s']=time.monotonic()-start;rows.append(r);csvwrite(a.out/'candidates.csv',rows);print('[humming tuning]',m,idx,r['status'],r['graph_us'],flush=True)
            del initial_audit,ia,raw_train,stock_refs
            baseline=next(z for z in ranked if z[1]==0);short=[baseline]+sorted([z for z in ranked if z[1]!=0])[:a.shortlist]
            b,q=qualify(lib,w,m,grid,a.seed_count,a.probes,lambda x:F.linear(x,w),a.lt_workspace_mib*1024**2,a.lt_full_algos);head.bind_native(b);caps=validated_caps(q,m,grid,a.seed_count,'all');es=caps;write(a.out/f'qualification_m{m}.json',dict(qualification=q,enabled=es))
            native=BatchSampler(m,n,max(grid),w.device,a.sample_k,a.top_p,a.temperature,a.fp64_gumbel)
            def make(c):
                undo=bind(head,{str(m):c})
                try:return DynamicCapacityPath(head,x,caps,a.seed_count,a.policy,'legacy',a.top_p,a.temperature,a.fp64_gumbel,enabled=es)
                finally:undo()
            paths={idx:make(c) for _,idx,c in short};byidx={idx:(us,c) for us,idx,c in short}
            def evaluate(ids,paths,phase):
                timings={idx:[] for idx in paths};failed=set()
                for i,ix in enumerate(ids):
                    xx=hs[ix].to(w.device).contiguous();seeds=torch.arange(m,device=w.device,dtype=torch.int64)+a.seed+(i+1)*1009+(100000 if phase=='holdout' else 0);pos=torch.arange(m,device=w.device,dtype=torch.int64)+(i+1)*17;native.seeds.copy_(seeds);native.pos.copy_(pos);ref=F.linear(xx,w);native.native(ref)
                    order=list(paths);order=order if i%2==0 else order[::-1]
                    for idx in order:
                        if idx in failed:continue
                        path=paths[idx];path.run(xx,seeds,pos);bad=audit(path,ref,native);route=int(path.sampler.route.item());cap=int(path.used_capacity[0].item());union=int(path.packed_count.item())
                        us=None
                        if not any(bad.values()):
                            us=bench(path.graph);bad=audit(path,ref,native)
                            bad['replay_state_bad']=int((route,cap,union)!=(int(path.sampler.route.item()),int(path.used_capacity[0].item()),int(path.packed_count.item())))
                        if any(bad.values()):
                            torch.save(dict(hidden=xx.cpu(),stock=ref.cpu(),seeds=seeds.cpu(),pos=pos.cpu(),stats=bad,index=idx,phase=phase),a.out/f'mismatch_m{m}_{phase}_i{idx}.pt')
                            pairs.append(dict(m=m,phase=phase,batch=i,index=idx,plain_us='',route=route,capacity=cap,union=union,audit_bad=sum(bad.values()),audit_detail=str(bad)))
                            csvwrite(a.out/'steps.csv',pairs)
                            if idx==0 or phase!='train':raise RuntimeError(f'M={m} {phase} {idx=} {bad=}; no plan published')
                            failed.add(idx);print(f'[humming tuning] full path rejected {m=} {idx=} {bad=}',flush=True);continue
                        timings[idx].append(us);pairs.append(dict(m=m,phase=phase,batch=i,index=idx,plain_us=us,route=route,capacity=cap,union=union,audit_bad=0))
                    csvwrite(a.out/'steps.csv',pairs)
                return {k:statistics.mean(v) for k,v in timings.items() if k not in failed and len(v)==len(ids)}
            train_times=evaluate(train,paths,'train');winner=min(train_times,key=train_times.get)
            if train_times[winner]>=train_times[0]*(1-a.min_gain):winner=0
            selected={i:paths[i] for i in dict.fromkeys((0,winner))};c=byidx[winner][1]
            # Freeze winner before seeing heldout. No re-ranking or tuning on holdout.
            write(a.out/f'selected_m{m}.json',dict(index=winner,config=c,train_us=train_times,full_path_rejected=sorted(set(paths)-set(train_times))))
            initial_holdout=[]
            for idx in dict.fromkeys((0,winner)):
                cfg=byidx[idx][1]
                if cfg is not None:startup_check(head,{str(m):cfg})
                z=hs[hold[0]].to(w.device).index_select(1,head.perm).contiguous();g,y=capture(lambda:invoke(layer,z,cfg),w.device)
                for i,ix in enumerate(hold):
                    xx=hs[ix].to(w.device).contiguous();z.copy_(xx.index_select(1,head.perm));ia=InitialAudit(head,xx,F.linear(xx,w));eager=invoke(layer,z,cfg);g.replay()
                    for kind,output in (('eager',eager),('graph',y)):
                        rr=ia.check(output,stats=True);initial_holdout.append(dict(index=idx,batch=i,kind=kind,**rr))
                        if not clean(rr):
                            csvwrite(a.out/f'initial_holdout_m{m}.csv',initial_holdout);raise RuntimeError(f'heldout initial interval mismatch M={m} index={idx}: {rr}; no plan published')
                del g,y
            csvwrite(a.out/f'initial_holdout_m{m}.csv',initial_holdout)
            hold_times=evaluate(hold,selected,'holdout')
            # Force both fallback routes on the exact selected graph; audit and require correct route.
            fast_row=next((r for r in pairs if r['m']==m and r['phase']=='holdout' and r['index']==winner and r['route']==0),None)
            if fast_row is None:raise RuntimeError(f'no fast heldout example M={m}; cannot validate both fallback routes')
            i=fast_row['batch'];xx=hs[hold[i]].to(w.device).contiguous();seeds=torch.arange(m,device=w.device,dtype=torch.int64)+a.seed+(i+1)*1009+100000;pos=torch.arange(m,device=w.device,dtype=torch.int64)+(i+1)*17;native.seeds.copy_(seeds);native.pos.copy_(pos);ref=F.linear(xx,w);native.native(ref)
            for label in ('head','sampler'):
                path=paths[winner];path.force.fill_(label=='head');path.sampler.force.fill_(label=='sampler');path.run(xx,seeds,pos);bad=audit(path,ref,native);route=int(path.sampler.route.item());path.force.zero_();path.sampler.force.zero_()
                if any(bad.values()) or (label=='head' and route!=3) or (label=='sampler' and (route in (0,3) or int(path.route.item())!=1)):raise RuntimeError(f'forced fallback failed {label} {bad}')
            results[str(m)]=dict(config=c,index=winner,train_batches=len(train),holdout_batches=len(hold),holdout_bad=0,initial_holdout_bad=0,baseline_gemm_us=baseline[0],tuned_gemm_us=byidx[winner][0],train_baseline_us=train_times[0],train_tuned_us=train_times[winner],holdout_baseline_us=hold_times[0],holdout_tuned_us=hold_times[winner],enabled=es,forced_fallback_ok=True)
            print('[humming tuning] selected',m,results[str(m)],flush=True);write(a.out/'partial.json',results)
            del path,paths,selected,native,refs,train_x;gc.collect();torch.cuda.synchronize();head._native_by_m.pop(m);b.close();torch.cuda.empty_cache()
        plan=dict(schema=SCHEMA,contract=CONTRACT,complete=True,identity=ident,source=source,shapes=results,note='conditional directed bounds/grouped directed bounds arithmetic assumptions; empirical initial interval and full native output audits; not a proof. Synthetic plan is not allowed for live.')
        write(a.out/'tuning_plan.json',plan);manifest.update(complete=True,shapes=results,gpu_after=gpu_snapshot());write(a.out/'manifest.json',manifest)
    from .report import summarize
    summarize(a.out)
if __name__=='__main__':main()
