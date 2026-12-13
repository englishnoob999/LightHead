"""All-M strict Head+native Sparse Sampler, combined CUDA Graph regression."""
import argparse,os,statistics
from pathlib import Path
from lighthead.utils.common import write,csvwrite,quantile,sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for s in ('model','asset','capture','out'):p.add_argument('--'+s,type=Path,required=True)
    p.add_argument('--m',type=int,default=1);p.add_argument('--variant',default='progressive_int5');p.add_argument('--pipeline',choices=['optimized','split'],default='optimized');p.add_argument('--layout',choices=['legacy'],default='legacy');p.add_argument('--policy',choices=['qualified','interval'],default='qualified');p.add_argument('--assume-native-rn',action='store_true');p.add_argument('--assume-humming-rn',action='store_true')
    p.add_argument('--limit',type=int,default=384);p.add_argument('--offset',type=int,default=0);p.add_argument('--timing-batches',type=int,default=192);p.add_argument('--fp64-batches',type=int,default=4);p.add_argument('--sample-k',type=int,default=20);p.add_argument('--seed-count',type=int,default=32);p.add_argument('--top-p',type=float,default=.95);p.add_argument('--temperature',type=float,default=.6);p.add_argument('--fp64-gumbel',action='store_true');p.add_argument('--draws',type=int,default=4)
    p.add_argument('--capacities',type=int,nargs='+',default=[512,768,1024,2048,4096]);p.add_argument('--ctas',type=int,default=512);p.add_argument('--warps',type=int,choices=[4,8],default=4);p.add_argument('--bound-group',type=int,default=256);p.add_argument('--seed-backend',choices=['hierarchical','torch'],default='hierarchical');p.add_argument('--grid',type=int,default=9);p.add_argument('--iters',type=int,default=3);p.add_argument('--probes',type=int,default=4);p.add_argument('--bench-iters',type=int,default=10);p.add_argument('--rounds',type=int,default=3);p.add_argument('--progress-every',type=int,default=4);p.add_argument('--profile-batches',type=int,default=0)
    p.add_argument('--capacity-policy',choices=['smallest','all'],default='smallest');p.add_argument('--head-timing',action='store_true');a=p.parse_args()
    if not a.assume_native_rn or not a.assume_humming_rn:p.error('read PROOF.md; explicit Native and Humming RN assumptions required')
    if not(1<=a.m<=16 and 1<=a.sample_k<=a.seed_count<=256 and 0<a.top_p<=1 and a.temperature>0 and a.limit>=a.m and a.offset>=0 and a.fp64_batches>=0 and a.profile_batches>=0 and max(a.capacities)<=4096 and min(a.capacities+[a.ctas,a.bound_group,a.grid,a.probes,a.draws,a.timing_batches,a.bench_iters,a.rounds,a.progress_every])>0):p.error('invalid parameters')
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',VLLM_MARLIN_USE_ATOMIC_ADD='0',VLLM_USE_FLASHINFER_SAMPLER='0',LIGHTHEAD_FORCE_PYTORCH_SAMPLER='1');os.environ.pop('VLLM_BATCH_INVARIANT',None)
    import torch
    import torch.nn.functional as F
    from lighthead.data.captures.data import load
    from lighthead.research.batch.qualification import qualify
    from lighthead.native.qualification_tools.dispatch import bits_bad
    from lighthead.core.metadata.head import ProgressiveResidualHead
    from lighthead.core.metadata.path import ProgressiveSamplingPath
    from lighthead.sampling.sampler import BatchSampler
    from lighthead.research.sampling.audit import audit
    from lighthead.bounds.directed.audit import audit_stages,audit_list
    from lighthead.research.screening.profile import profile
    if not torch.cuda.is_available():p.error('CUDA required')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    if hasattr(torch.backends.cuda.matmul,'allow_fp16_accumulation'):torch.backends.cuda.matmul.allow_fp16_accumulation=False
    a.device='cuda';a.out.mkdir(parents=True,exist_ok=False);info=dict(complete=False,settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,note='Conditional Head and sampler certificates; qualified Native empirical; combined standalone graph, not live vLLM.')
    write(a.out/'summary.json',info)
    def bench(fn):
        times=[]
        for _ in range(a.rounds):
            e0=torch.cuda.Event(enable_timing=True);e1=torch.cuda.Event(enable_timing=True);e0.record()
            for _ in range(a.bench_iters):fn()
            e1.record();e1.synchronize();times.append(e0.elapsed_time(e1)*1000/a.bench_iters)
        return statistics.median(times)
    def gate(stats):return {k:v for k,v in stats.items() if v and (k.endswith(('_bad','_missing')) or k=='head_missing')}
    with torch.inference_mode():
        requested=a.limit;a.limit+=a.offset;asset,w,hs,_,_=load(a);a.limit=requested;hs=hs[a.offset:a.offset+requested];n,d=w.shape;m=a.m;nb=len(hs)//m
        if len(hs)!=requested or max(a.capacities)>n:raise ValueError('capture/capacity mismatch')
        info['asset_sha']=sha(a.asset);info['head_sha']=asset['meta']['sha256_fp16'];write(a.out/'summary.json',info)
        q=qualify(w,m,sorted(set(a.capacities)),a.probes,[],lambda s:print(s,flush=True));write(a.out/'dispatch.json',q);caps=[c for c in q['native'] if c>=m*a.seed_count]
        if not caps:info.update(complete=True,status='unsupported',variants=[]);write(a.out/'summary.json',info);return
        if a.capacity_policy=='smallest':caps=caps[:1]
        head=ProgressiveResidualHead(w,asset,a.variant,a.bound_group,a.grid,a.iters,a.ctas,'humming',pipeline=a.pipeline,warps=a.warps,seed_backend=a.seed_backend);head.sample_k=a.sample_k
        x=hs[:m].to(w.device).contiguous();print('[grouped directed bounds] constructing combined graph',flush=True)
        path=ProgressiveSamplingPath(head,x,caps,a.seed_count,a.policy,a.layout,a.top_p,a.temperature,a.fp64_gumbel);print('[grouped directed bounds] combined graph ready',flush=True)
        sx=x.clone();native=BatchSampler(m,n,max(caps),w.device,a.sample_k,a.top_p,a.temperature,a.fp64_gumbel)
        side=torch.cuda.Stream(device=w.device);side.wait_stream(torch.cuda.current_stream(w.device))
        with torch.cuda.stream(side):native.native(F.linear(sx,w))
        torch.cuda.current_stream(w.device).wait_stream(side);torch.cuda.synchronize();sg=torch.cuda.CUDAGraph()
        with torch.cuda.graph(sg):stock_logits=F.linear(sx,w);native.native(stock_logits)
        ag=None
        if True:
            ax=x.clone();side=torch.cuda.Stream(device=w.device);side.wait_stream(torch.cuda.current_stream(w.device))
            with torch.cuda.stream(side):head.candidates(ax,path.seed_cap,a.seed_count,True)
            torch.cuda.current_stream(w.device).wait_stream(side);torch.cuda.synchronize();ag=torch.cuda.CUDAGraph()
            with torch.cuda.graph(ag):ast=head.candidates(ax,path.seed_cap,a.seed_count,True)
        def check(x,seeds,pos,fp=False,snapshot=False):
            sx.copy_(x);native.seeds.copy_(seeds);native.pos.copy_(pos);sg.replay();path.run(x,seeds,pos)
            # Full stock graph vs eager: bit qualification remains shape-specific.
            ref=F.linear(x,w);stats=audit(path,stock_logits,native.filtered,native.token,fp);stats['stock_bits_bad']=bits_bad(stock_logits,ref);stats['actual_bound_bad']=int(((ref.float()<path.state['lower'])|(ref.float()>path.state['upper'])|~torch.isfinite(path.state['lower'])|~torch.isfinite(path.state['upper'])).sum().item());stats['actual_list_bad']=audit_list(path.state);stats['seed_value_bits_bad']=bits_bad(path.state['seed_values'].half().contiguous(),ref.gather(1,path.state['seed']).contiguous())
            if ag is not None and snapshot:
                ax.copy_(x);ag.replay();stats.update({'graph_'+k:v for k,v in audit_stages(ast,ref,head.sample_k).items()});stats['graph_list_bad']=audit_list(ast);stats['graph_mask_bad']=int((ast['mask']!=path.mask()).sum().item())
            return stats
        seeds=torch.arange(m,device=w.device,dtype=torch.int64)+120001;pos=torch.arange(m,device=w.device,dtype=torch.int64)
        for kind in ('head','sampler','recovery'):
            path.force.fill_(kind=='head');path.sampler.force.fill_(kind=='sampler');z=check(x,seeds,pos)
            if gate(z):raise RuntimeError(f'forced {kind}: {gate(z)}')
            if kind=='head' and (int(path.route.item())!=0 or int(path.sampler.route.item())!=3):raise RuntimeError('forced head fallback failed')
            if kind=='sampler' and int(path.route.item())==1 and int(path.sampler.route.item()) not in (1,2,4):raise RuntimeError('forced sampler fallback failed')
        print('[grouped directed bounds] forced head/sampler/recovery passed',flush=True)
        hp=ProgressiveSamplingPath(head,x,caps,a.seed_count,a.policy,a.layout,a.top_p,a.temperature,a.fp64_gumbel,head_only=True) if a.head_timing else None
        rows=[];tids=set(torch.linspace(0,nb-1,min(nb,a.timing_batches)).long().unique().tolist());fpids=set(torch.linspace(0,nb-1,min(nb,a.fp64_batches)).long().unique().tolist()) if a.fp64_batches else set()
        for i in range(nb):
            x=hs[i*m:(i+1)*m].to(w.device).contiguous();row=dict(m=m,batch=i,stock_us=None,combined_us=None);counts=[0]*5;head_fallback=0
            for j in range(a.draws):
                seeds=torch.arange(m,device=w.device,dtype=torch.int64)+120001+(i*a.draws+j)*1009;pos=torch.arange(m,device=w.device,dtype=torch.int64)+i*17+j
                stats=check(x,seeds,pos,i in fpids and j==0,j==0);bad=gate(stats)
                for k,v in stats.items():row[k]=row.get(k,0)+v
                if bad:
                    rows.append(row);csvwrite(a.out/'steps.csv',rows);torch.save(dict(hidden=x.cpu(),stock=stock_logits.cpu(),output=path.head_output().cpu(),keys=path.keys.cpu(),row=row),a.out/'mismatch.pt');raise RuntimeError(str(bad))
                r=int(path.sampler.route.item());counts[r]+=1;head_fallback+=int(path.route.item()==0)
            row.update({f'route_{j}':v for j,v in enumerate(counts)});row['head_fallback']=head_fallback;row['last_route']=int(path.sampler.route.item());row['initial_rows']=int(path.state['initial'].sum().item());row['union_rows']=int(path.packed_count.item());row['used_capacity']=int(path.used_capacity.sum().item())
            if i in tids:
                if i%2:row['combined_us']=bench(path.graph.replay);row['stock_us']=bench(sg.replay)
                else:row['stock_us']=bench(sg.replay);row['combined_us']=bench(path.graph.replay)
            if hp is not None and i in tids:
                hp.x.copy_(x);hp.graph.replay();row['head_us']=bench(hp.graph.replay)
            rows.append(row)
            if (i+1)%a.progress_every==0 or i+1==nb:print('[grouped directed bounds]',i+1,nb,'routes',counts,'initial',row['initial_rows'],'union',row['union_rows'],flush=True);csvwrite(a.out/'steps.csv',rows)
        ts=[r['combined_us'] for r in rows if r['combined_us'] is not None];ss=[r['stock_us'] for r in rows if r['stock_us'] is not None];draw_batches=nb*a.draws
        keys=set().union(*(r.keys() for r in rows));metrics={k:sum(r.get(k,0) for r in rows) for k in keys if k.endswith(('_bad','_missing','_ambiguous','_delta')) or k.startswith('route_') or k in ('head_fallback','head_missing')}
        res=dict(method=a.variant,m=m,pipeline=a.pipeline,layout=a.layout,policy=a.policy,top_p=a.top_p,temperature=a.temperature,sample_k=a.sample_k,draws=a.draws,tokens=nb*m,token_draws=draw_batches*m,batches=nb,timed_batches=len(ts),combined_us_mean=statistics.mean(ts),combined_us_p95=quantile(ts,.95),stock_us_mean=statistics.mean(ss),speedup=statistics.mean(ss)/statistics.mean(ts),fast_rate=metrics['route_0']/draw_batches,additional_mib=head.additional_mib,initial_rows_mean=statistics.mean(r['initial_rows']/m for r in rows),union_rows_p95=quantile([r['union_rows'] for r in rows],.95),qualified_native=caps,status='passed',**metrics)
        fast=[r['combined_us'] for r in rows if r['combined_us'] is not None and r['last_route']==0];slow=[r['combined_us'] for r in rows if r['combined_us'] is not None and r['last_route']!=0]
        res.update(fast_timed_batches=len(fast),fallback_timed_batches=len(slow),fast_us_mean=statistics.mean(fast) if fast else None,fallback_us_mean=statistics.mean(slow) if slow else None,capacity_policy=a.capacity_policy)
        if hp is not None:
            ht=[r['head_us'] for r in rows if 'head_us' in r];res.update(head_us_mean=statistics.mean(ht),head_us_p95=quantile(ht,.95))
        csvwrite(a.out/'ablation.csv',[res]);info.update(complete=True,status='passed',variants=[res]);write(a.out/'summary.json',info);print(res,flush=True)
        if a.profile_batches:profile(path,hs,min(nb,a.profile_batches),a.out/'profile')
if __name__=='__main__':
    import faulthandler;faulthandler.enable();main()
