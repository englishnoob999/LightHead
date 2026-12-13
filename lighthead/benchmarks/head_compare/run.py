"""Paired capture benchmark: certified/approximate Top-k, greedy, and full categorical are separate tasks."""
import argparse,os,sys,gc,json,statistics as st,random,traceback,subprocess,inspect
from pathlib import Path
from lighthead.utils.common import write,csvwrite,sha,quantile,gpu_snapshot
from lighthead.tuning.search import split_indices


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for s in ('model','asset','capture','dispatch-plan','out'):p.add_argument('--'+s,type=Path,required=True)
    p.add_argument('--tuning-plan',type=Path)
    p.add_argument('--batch-sizes',type=int,nargs='+',default=[1,2,4,8,16]);p.add_argument('--methods',nargs='+',choices=['proposed','flashsampling'],default=['proposed','flashsampling'])
    p.add_argument('--suites',nargs='+',choices=['head','greedy','filtered','categorical'],default=['head','greedy','filtered','categorical'])
    p.add_argument('--train-batches',type=int,default=8);p.add_argument('--holdout-batches',type=int,default=64);p.add_argument('--iters',type=int,default=16);p.add_argument('--rounds',type=int,default=3);p.add_argument('--qualification-probes',type=int,default=8);p.add_argument('--seed',type=int,default=1400000);p.add_argument('--fmms-tiles',nargs='+',choices=['32x64','64x32','64x64','128x32','128x64'],default=['64x64','128x32','128x64']);p.add_argument('--fmms-no-port',action='store_true');p.add_argument('--categorical-draws',type=int,default=0,help='optional draws per heldout row (diagnostic, not statistical proof; default 0)');p.add_argument('--assume-native-rn',action='store_true');p.add_argument('--assume-humming-rn',action='store_true');p.add_argument('--assume-screen-rn',action='store_true')
    p.add_argument('--flashsampling-repo',type=Path,default=Path(os.environ.get('LIGHTHEAD_FLASHSAMPLING_REPO','third_party/FlashSampling')))
    return p


def repo_info(root):
    try:return subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True,timeout=5).strip()
    except (OSError,subprocess.SubprocessError):return None


def select_train(rows):
    """Never select on holdout. Select only eligible training configurations, never on holdout."""
    good=[r for r in rows if r.get('status')=='ok' and r.get('eligible',False)]
    families={}
    for r in good:
        family=r['family'];old=families.get(family)
        if old is None or (r['mean_us'],r['label'])<(old['mean_us'],old['label']):families[family]=r
    return list(families.values())


def main():
    p=parser();a=p.parse_args()
    if not(a.assume_native_rn and a.assume_humming_rn and a.assume_screen_rn):p.error('explicit RN assumptions required; see README')
    if not all(1<=m<=16 for m in a.batch_sizes) or min(a.train_batches,a.holdout_batches,a.iters,a.rounds,a.qualification_probes)<1 or a.categorical_draws<0:p.error('invalid geometry')
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',VLLM_MARLIN_USE_ATOMIC_ADD='0',VLLM_USE_FLASHINFER_SAMPLER='0',LIGHTHEAD_FORCE_PYTORCH_SAMPLER='1');os.environ.pop('VLLM_BATCH_INVARIANT',None)
    # Do not inherit older experiment-specific QuantHead quantization overrides.
    for name in ('HS074_MODE','HS075_VARIANT','HS075_BITS'):os.environ.pop(name,None)
    import torch
    import torch.nn.functional as F
    import triton
    from lighthead.data.captures.data import load
    from lighthead.native.lt_backend.native import open_library,qualify,capture
    from lighthead.native.lt_backend.head import NativeRescoreHead
    from lighthead.native.lt_backend.gate import geometry,validated_caps
    from lighthead.tuning.runtime import load_plan,bind,startup_check,plan_digest
    from lighthead.dispatch.policy import load_dispatch,make_path
    from lighthead.sampling.sampler import BatchSampler
    from .paths import head_only_path_class,dense_result,candidate_metrics,FmmsPort
    if not torch.cuda.is_available():p.error('CUDA required')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    if hasattr(torch.backends.cuda.matmul,'allow_fp16_accumulation'):torch.backends.cuda.matmul.allow_fp16_accumulation=False
    a.out.mkdir(parents=True,exist_ok=False)
    cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()};manifest=dict(complete=False,settings=cfg,gpu=gpu_snapshot(),torch=str(torch.__version__),triton=triton.__version__,source='captured_rows_regrouped',errors=[]);write(a.out/'manifest.json',manifest)
    steps=[];trials=[];summary=[];errors=[];selected=[]
    def flush():
        csvwrite(a.out/'steps.csv',steps);csvwrite(a.out/'train.csv',trials);csvwrite(a.out/'comparison.csv',summary);write(a.out/'selected.json',selected);write(a.out/'errors.json',errors)
    def error(method,m,suite,phase,e):
        row=dict(method=method,m=m,suite=suite,phase=phase,error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc());errors.append(row);manifest['errors']=errors;print('[head comparison] ERROR',row['method'],row['m'],row['error'],flush=True);flush();write(a.out/'manifest.json',manifest)
    def clean():gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache()
    def bench(graph):
        z=[]
        for _ in range(a.rounds):
            e0=torch.cuda.Event(enable_timing=True);e1=torch.cuda.Event(enable_timing=True);e0.record()
            for _ in range(a.iters):graph.replay()
            e1.record();e1.synchronize();z.append(e0.elapsed_time(e1)*1000/a.iters)
        return st.median(z)
    def pair(g,base,i):
        if i%2:return (bench(g),bench(base))
        b=bench(base);return (bench(g),b)
    fmms=None
    if 'flashsampling' in a.methods:
        try:
            root=a.flashsampling_repo.resolve()
            if not (root/'src/fused_mm_sampling/core.py').exists():raise FileNotFoundError('clone official FlashSampling repository; see fetch_upstream.sh')
            sys.path.insert(0,str(root/'src'));from fused_mm_sampling.core import fused_mm_sample_triton as fmms
            if Path(inspect.getsourcefile(inspect.unwrap(fmms))).resolve()!=root/'src/fused_mm_sampling/core.py':raise RuntimeError('unexpected FlashSampling import path')
            manifest['flashsampling_upstream']=dict(commit=repo_info(root),file_sha=sha(root/'src/fused_mm_sampling/core.py'))
        except Exception as e:fmms=None;error('flashsampling_official',0,'all','import',e)
    with torch.inference_mode():
        a.device='cuda';a.limit=0;asset,w,hs,cref,labels=load(a);del cref,labels;w=w.contiguous();n,d=w.shape;dev=w.device
        if hs.dtype!=torch.float16 or not bool(torch.isfinite(hs).all()) or not bool(torch.isfinite(w).all()):raise ValueError('finite FP16 required')
        dp=json.loads(a.dispatch_plan.read_text());s=dp['settings'];variant=s['variant'];k0=s['sample_k'];pv=s['top_p'];temp=s['temperature'];seed_count=s['seed_count'];fp64=dp.get('fp64_gumbel',False)
        from lighthead.hardware import signature
        choices=load_dispatch(a.dispatch_plan,plan_digest(a.tuning_plan),sha(a.asset),s,a.batch_sizes,hardware=signature());identity=asset['meta']['sha256_fp16'];manifest.update(n=n,d=d,identity=identity,asset_sha=sha(a.asset),tuning_sha=plan_digest(a.tuning_plan),dispatch_sha=sha(a.dispatch_plan),input_rows=len(hs),sampler=dict(k=k0,p=pv,temp=temp,fp64=fp64));write(a.out/'manifest.json',manifest)
        head=None;lib=None
        if 'proposed' in a.methods:
            head=NativeRescoreHead(w,asset,variant,s['bound_group'],9,3,s['ctas'],'humming',pipeline=s['pipeline'],warps=s['warps'],seed_backend=s['seed_backend']);head.sample_k=k0
            plan=load_plan(a.tuning_plan,head,sha(a.asset),variant,a.batch_sizes);startup_check(head,plan);bind(head,plan);F.linear(torch.zeros((1,d),device=dev,dtype=w.dtype),w);torch.cuda.synchronize();lib=open_library(a.out/'lt_build')
        def fmms_port_trials(suite,m,train,hold,x0,sx,sg):
            if 'flashsampling' not in a.methods or a.fmms_no_port:return
            greedy=suite=='greedy'
            for half in (False,True):
                family='fmms_port_'+('fp16_output' if half else 'fp32_acc')
                def evaluate(tile,indices,phase):
                    path=FmmsPort(x0,w,tile,temp,greedy,half);rr=[];hit=0;bad=0
                    for i,ix in enumerate(indices):
                        x=hs[ix].to(dev).contiguous();sx.copy_(x);path.run(x,a.seed+i+int(phase=='holdout')*100000);y=path.output.reshape(-1)
                        bad+=int(((y<0)|(y>=n)).sum().item())
                        if greedy:hit+=int((y==F.linear(x,w).argmax(1)).sum().item())
                        rr.append(pair(path.graph,sg,i))
                    if bad:raise RuntimeError('invalid FMMS port token IDs')
                    label=family+'_'+tile;row=dict(m=m,suite=suite,method='flashsampling_ada_port',family=family,label=label,phase=phase,config=dict(tile=tile,round_half=half),status='ok',eligible=True,rows=m*len(rr),mean_us=st.mean(v[0] for v in rr),p95_us=quantile([v[0] for v in rr],.95),reference_us=st.mean(v[1] for v in rr),paired_speedup=st.median(v[1]/v[0] for v in rr),invalid_token_ids=0,top1_match=hit/(m*len(rr)) if greedy else '')
                    del path;clean();return row
                rr=[]
                for tile in a.fmms_tiles:
                    try:row=evaluate(tile,train,'train');rr.append(row);trials.append(row);flush()
                    except Exception as e:error(family+'_'+tile,m,suite,'train',e);clean()
                for win in select_train(rr):
                    selected.append(win);flush()
                    try:row=evaluate(win['config']['tile'],hold,'holdout');summary.append(row);print('[head comparison] holdout',row,flush=True);flush()
                    except Exception as e:error(win['label'],m,suite,'holdout',e);clean()
        for m in sorted(set(a.batch_sizes)):
            train,hold=split_indices(len(hs),m,a.train_batches,a.holdout_batches);x0=hs[train[0]].to(dev).contiguous();b=None;caps=[];choice=choices[str(m)]
            if head is not None:
                grid=geometry(n,k0,seed_count,m);b,q=qualify(lib,w,m,grid,seed_count,a.qualification_probes,lambda x:F.linear(x,w),s['lt_workspace_mib']*1024**2,s['lt_full_algos']);head.bind_native(b);caps=validated_caps(q,m,grid,seed_count,'all');write(a.out/f'qualification_m{m}.json',q)
                if not caps or not set(choice['caps'])<=set(caps):raise RuntimeError('conditional dispatch capacities failed fresh qualification')
            for suite in a.suites:
                print(f'[head comparison] M={m} suite={suite}',flush=True)
                if suite in ('head','greedy'):
                    outk=k0 if suite=='head' else 1;sx=x0.clone()
                    def dense_fn():return dense_result(F.linear(sx,w),outk)
                    sg,sy=capture(dense_fn,dev)
                    def eval_head(path,label,family,method,indices,phase,config):
                        rr=[]
                        for i,ix in enumerate(indices):
                            xx=hs[ix].to(dev).contiguous();ref=F.linear(xx,w)
                            if not bool(torch.isfinite(ref).all()):raise RuntimeError('nonfinite stock logits')
                            path.run_head(xx) if hasattr(path,'run_head') else path.run(xx)
                            obs,_=path.observed(ref);v=path.outv;iid=path.outi
                            if not bool(((iid>=0)&(iid<n)).all()) or not bool(torch.isfinite(v).all()):raise RuntimeError('invalid output top-k')
                            rv=ref.gather(1,iid.long());gold=ref.topk(outk,dim=1).values
                            output_value_bad=int((rv.view(torch.int16)!=v.contiguous().view(torch.int16)).sum().item());topvalue_bad=int((v.contiguous().view(torch.int16)!=gold.contiguous().view(torch.int16)).sum().item());top1_bad=int((iid[:,0]!=ref.argmax(1)).sum().item())
                            # Strict values+membership, ties need not have same torch.topk arbitrary order.
                            gold_ids=ref.topk(outk,dim=1).indices
                            obs.update(output_value_bad=output_value_bad,topvalue_bad=topvalue_bad,top1_bad=top1_bad,top1_score_bad=int((rv[:,0]!=ref.amax(1)).sum().item()),output_topk_hits=int((iid[:,:,None]==gold_ids[:,None,:]).any(2).sum().item()))
                            if method=='proposed' and (obs['bound_bad'] or obs['cert_missing'] or obs['head_bit_bad'] or output_value_bad or topvalue_bad or (suite=='greedy' and top1_bad)):
                                torch.save(dict(hidden=xx.cpu(),ref=ref.cpu(),ids=iid.cpu(),values=v.cpu(),obs=obs),a.out/f'proposed_bad_{m}_{suite}_{phase}_{i}.pt');raise RuntimeError(f'proposed audit failure {obs}')
                            sx.copy_(xx);sg.replay();bv,bi=sy
                            if not bool((bv==gold).all()):raise RuntimeError('dense graph/reference mismatch')
                            us,base=pair(path.graph,sg,i)
                            row=dict(m=m,suite=suite,phase=phase,batch=i,method=method,label=label,family=family,us=us,reference_us=base,rows=m,**obs);rr.append(row);steps.append(row)
                        def count(key):return sum(int(r.get(key) or 0) for r in rr)
                        eligible=(method!='proposed' or not(count('bound_bad') or count('cert_missing'))) and not count('duplicate_candidates')
                        row=dict(m=m,suite=suite,phase=phase,method=method,label=label,family=family,config=config,status='ok' if eligible else 'invalid_certificate',eligible=eligible,batches=len(rr),rows=m*len(rr),mean_us=st.mean(r['us'] for r in rr),p95_us=quantile([r['us'] for r in rr],.95),reference_us=st.mean(r['reference_us'] for r in rr),paired_speedup=st.median(r['reference_us']/r['us'] for r in rr),fallback_fraction=count('fallback')/len(rr),mean_candidates=st.mean(r['candidates'] for r in rr),mean_requested=st.mean(float(r.get('requested') or 0) for r in rr),bound_bad=count('bound_bad'),cert_missing=count('cert_missing'),head_bit_bad=count('head_bit_bad'),head_values=count('head_values'),output_value_bad=count('output_value_bad'),topvalue_bad=count('topvalue_bad'),top1_match=1-count('top1_bad')/(m*len(rr)),top1_score_match=1-count('top1_score_bad')/(m*len(rr)),output_topk_id_recall=count('output_topk_hits')/(m*outk*len(rr)),topk_recall=(count('topk_recalled')+sum(m*outk for r in rr if 'topk_recalled' not in r))/(m*outk*len(rr)))
                        return row
                    # Dense baseline measured independently on exactly the same holdout.
                    dense_times=[]
                    for ix in hold:sx.copy_(hs[ix].to(dev));dense_times.append(bench(sg))
                    summary.append(dict(m=m,suite=suite,method='fp16_dense',label='fp16_dense',phase='holdout',status='ok',rows=m*len(hold),mean_us=st.mean(dense_times),p95_us=quantile(dense_times,.95),top1_match=1.0,topk_recall=1.0,head_bit_bad=0));flush()
                    if head is not None:
                        try:
                            if choice['mode']!='fixed_capacity':raise RuntimeError('head-only adapter requires fixed-capacity conditional dispatch plan; do not approximate dynamic timing')
                            hcls=head_only_path_class();path=hcls(head,x0,caps,seed_count,s['policy'],'legacy',pv,temp,fp64,enabled=choice['caps'],outk=outk)
                            row=eval_head(path,'lighthead_fixed_head','proposed','proposed',hold,'holdout',choice);summary.append(row);print('[head comparison]',row,flush=True);flush();del path;clean()
                        except Exception as e:error('proposed',m,suite,'holdout',e);raise
                    # Official FlashSampling greedy returns token directly, not a Top-k head.
                    if suite=='greedy' and fmms is not None:
                        try:
                            xx=x0.clone();tt=torch.tensor(temp,device=dev,dtype=torch.float32)
                            g,y=capture(lambda:fmms(weights=w,hidden_states=xx,num_samples=1,temperature=tt,seed=a.seed,greedy_sampling=True),dev);rr=[];hit=0
                            for i,ix in enumerate(hold):
                                x=hs[ix].to(dev);xx.copy_(x);sx.copy_(x);g.replay();ref=F.linear(x,w);hit+=int((y.reshape(-1)==ref.argmax(1)).sum().item());us,base=pair(g,sg,i);rr.append((us,base))
                            summary.append(dict(m=m,suite=suite,method='flashsampling_official',label='fmms_greedy',phase='holdout',status='ok',rows=m*len(hold),mean_us=st.mean(z[0] for z in rr),reference_us=st.mean(z[1] for z in rr),paired_speedup=st.median(z[1]/z[0] for z in rr),top1_match=hit/(m*len(hold))));del g,y;clean();flush()
                        except Exception as e:error('flashsampling_official',m,suite,'holdout',e);clean()
                    if suite=='greedy':fmms_port_trials(suite,m,train,hold,x0,sx,sg)
                    del sg,sy;clean()
                elif suite=='filtered':
                    # Same top-k/p/temp as conditional dispatch. No FMMS categorical result in this table.
                    from vllm.v1.sample.ops import topk_topp_sampler as ops
                    from vllm.v1.worker.gpu.sample.gumbel import apply_temperature,gumbel_sample
                    sx=x0.clone();native=BatchSampler(m,n,max(caps) if caps else max(64,k0),dev,k0,pv,temp,fp64)
                    def native_fn():native.native(F.linear(sx,w));return native.token
                    sg,sy=capture(native_fn,dev)
                    times=[]
                    for i,ix in enumerate(hold):
                        sx.copy_(hs[ix].to(dev));native.seeds.fill_(a.seed+i);native.pos.fill_(i);times.append(bench(sg))
                    summary.append(dict(m=m,suite=suite,method='fp16_legacy',label='fp16_legacy',phase='holdout',status='ok',mean_us=st.mean(times),p95_us=quantile(times,.95),rows=m*len(hold)));flush()
                    try:
                        qx=x0.clone();qrita=ops.apply_top_k_top_p_triton
                        def q_fn():
                            zz=F.linear(qx,w).float();apply_temperature(zz,native.mapping,native.temperature);zz=qrita(zz,native.K,native.P,has_topp_only_rows=False)
                            return gumbel_sample(zz,native.mapping,native.temperature,native.seeds,native.pos,apply_temperature=False,is_drafting=False,use_fp64=fp64)
                        qg,qy=capture(q_fn,dev);rr=[]
                        for i,ix in enumerate(hold):
                            xx=hs[ix].to(dev);qx.copy_(xx);sx.copy_(xx);native.seeds.fill_(a.seed+i);native.pos.fill_(i);rr.append(pair(qg,sg,i))
                        summary.append(dict(m=m,suite=suite,method='fp16_qrita',label='fp16_qrita',phase='holdout',status='ok',mean_us=st.mean(v[0] for v in rr),reference_us=st.mean(v[1] for v in rr),paired_speedup=st.median(v[1]/v[0] for v in rr),rows=m*len(hold)));del qg,qy;clean();flush()
                    except Exception as e:error('qrita',m,suite,'holdout',e)
                    if head is not None:
                        path=make_path(choice['mode'],head,x0,caps,seed_count,s['policy'],'legacy',pv,temp,fp64,enabled=choice['caps']);rr=[];fast=0
                        for i,ix in enumerate(hold):
                            xx=hs[ix].to(dev);sx.copy_(xx);seeds=torch.arange(m,device=dev,dtype=torch.long)+a.seed+i*m;pos=torch.full_like(seeds,i);native.seeds.copy_(seeds);native.pos.copy_(pos);sg.replay();path.run(xx,seeds,pos)
                            ref=F.linear(xx,w);th=ref.topk(k0,dim=1).values[:,-1:];mask=path.mask();out=path.head_output();take=mask if int(path.route.item()) else torch.ones_like(mask);bounds=path.state;bad=int(((ref>=th)&~mask).sum())+int((out[take].contiguous().view(torch.int16)!=ref[take].contiguous().view(torch.int16)).sum())+int((path.sampler.token!=sy).sum())+int((path.sampler.materialize(path.keys).view(torch.int32)!=native.filtered.view(torch.int32)).sum())+int(((ref.float()<bounds['lower'])|(ref.float()>bounds['upper'])|~torch.isfinite(bounds['lower'])|~torch.isfinite(bounds['upper'])).sum())
                            if bad:raise RuntimeError(f'proposed filtered audit failed M={m} batch={i}: {bad}')
                            fast+=int(path.sampler.route.item()==0);rr.append(pair(path.graph,sg,i))
                        summary.append(dict(m=m,suite=suite,method='proposed',label='lighthead_head_sampler',phase='holdout',status='ok',mean_us=st.mean(v[0] for v in rr),reference_us=st.mean(v[1] for v in rr),paired_speedup=st.median(v[1]/v[0] for v in rr),rows=m*len(hold),shadow_bad=0,compact_fraction=fast/len(hold)));del path;clean();flush()
                    del sg,sy,native;clean()
                elif suite=='categorical':
                    # Full-vocabulary temperature-only. Proposed top-k algorithm is not applicable.
                    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
                    sx=x0.clone();tt=torch.tensor(temp,device=dev,dtype=torch.float32);mapping=torch.arange(m,device=dev,dtype=torch.int32);temps=torch.full((m,),temp,device=dev,dtype=torch.float32);seeds=torch.arange(m,device=dev,dtype=torch.long)+a.seed;pos=torch.zeros_like(seeds)
                    def base_fn():return gumbel_sample(F.linear(sx,w).float(),mapping,temps,seeds,pos,apply_temperature=True,is_drafting=False,use_fp64=fp64)
                    sg,sy=capture(base_fn,dev);times=[]
                    for i,ix in enumerate(hold):sx.copy_(hs[ix].to(dev));pos.fill_(i);times.append(bench(sg))
                    summary.append(dict(m=m,suite=suite,method='fp16_dense_gumbel',label='fp16_dense_gumbel',phase='holdout',status='ok',mean_us=st.mean(times),p95_us=quantile(times,.95),rows=m*len(hold)));flush()
                    if fmms is not None:
                        try:
                            xx=x0.clone();g,y=capture(lambda:fmms(weights=w,hidden_states=xx,num_samples=1,temperature=tt,seed=a.seed,greedy_sampling=False),dev);rr=[];bad=0
                            for i,ix in enumerate(hold):
                                x=hs[ix].to(dev);xx.copy_(x);sx.copy_(x);pos.fill_(i);g.replay();bad+=int(((y<0)|(y>=n)).sum().item());rr.append(pair(g,sg,i))
                            if bad:raise RuntimeError('FMMS invalid token IDs')
                            row=dict(m=m,suite=suite,method='flashsampling_official',label='fmms_categorical',phase='holdout',status='ok',mean_us=st.mean(v[0] for v in rr),reference_us=st.mean(v[1] for v in rr),paired_speedup=st.median(v[1]/v[0] for v in rr),rows=m*len(hold),invalid_token_ids=bad,seed_note='fixed replay seed; no token equality or distribution claim')
                            if a.categorical_draws:
                                # Expensive optional diagnostic on first holdout batch, different RNG seeds.
                                xx.copy_(hs[hold[0]].to(dev));ref=F.linear(xx,w).float();probs=(ref/temp).softmax(1);draws=[]
                                for j in range(a.categorical_draws):draws.append(fmms(weights=w,hidden_states=xx,num_samples=1,temperature=tt,seed=a.seed+j+1,greedy_sampling=False).reshape(-1))
                                got=torch.stack(draws,1).long();top=probs.argmax(1,keepdim=True);row['empirical_top1_frequency']=float((got==top).float().mean());row['expected_top1_frequency']=float(probs.gather(1,top).mean());row['categorical_draws_per_row']=a.categorical_draws
                            summary.append(row);del g,y;clean();flush()
                        except Exception as e:error('flashsampling_official',m,suite,'holdout',e);clean()
                    fmms_port_trials(suite,m,train,hold,x0,sx,sg)
                    del sg,sy;clean()
            if head is not None:head._native_by_m.pop(m);b.close();clean()
        manifest.update(complete=True,all_requested_success=not bool(errors),errors=errors,gpu_after=gpu_snapshot());flush();write(a.out/'manifest.json',manifest)
    print(f'[head comparison] done: {a.out}/comparison.csv; failures={len(errors)}; see manifest/errors.json',flush=True)

if __name__=='__main__':main()
