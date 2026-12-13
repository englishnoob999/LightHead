"""Empirical shape qualification for the actual batched stock F.linear.
No qualification inherited from M1. Real checkpoint weights; synthetic probes only.
"""
import torch
import torch.nn.functional as F
from lighthead.native.qualification_tools.dispatch import signature,bits_bad
from lighthead.core.batch.spec import windows

@torch.inference_mode()
def qualify(w,m,capacities,probes,compute_ms,progress=print):
    n,k=w.shape;device=w.device
    rng=torch.Generator(device='cpu').manual_seed(11300+m)
    ids=torch.randperm(n,generator=rng)[:max(capacities)].to(device)
    xs=[]
    for j in range(probes):
        z=torch.randn((m,k),generator=rng)*(.125,1.,4.,.5)[j%4]
        if j%4==3:z[:,::2]*=8
        xs.append(z.half().to(device))
    refs=[F.linear(x,w).index_select(1,ids) for x in xs]
    if not all(bool(torch.isfinite(r).all()) for r in refs):raise ValueError('nonfinite qualification reference')
    full_sig=signature(lambda:F.linear(xs[0],w),device)
    records=[]
    for im in sorted(set([m]+[v for v in compute_ms if 1<=v<m])):
        for cap in sorted(set(capacities)):
            packed=w.index_select(0,ids[:cap]);xx=xs[0][:im].clone();sig=signature(lambda:F.linear(xx,packed),device)
            # Graph uses same contiguous gathered shape and row0 padding as runtime.
            side=torch.cuda.Stream(device=device);side.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(side):
                for _ in range(2):F.linear(xx,packed)
            torch.cuda.current_stream(device).wait_stream(side);torch.cuda.synchronize(device)
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):y=F.linear(xx,packed)
            bad=graph_bad=values=0
            # Exact runtime padding styles, plus duplicate/permuted rows used by seed GEMM.
            patterns=[]
            for active in sorted({cap,max(1,cap//2),min(32,cap),1}):
                patterns.append((torch.arange(active,device=device), 'row0'))
                if active<cap:patterns.append((torch.arange(active,device=device),'zero'))
            active=min(cap,max(32,m*32));idx=torch.randint(cap,(active,),generator=rng).to(device)
            patterns.append((idx,'row0'))
            for idx,pad in patterns:
                active=idx.numel();picked=w.index_select(0,ids[idx]);packed.zero_();packed[:active].copy_(picked)
                if pad=='row0' and active<cap:packed[active:].copy_(w[:1].expand(cap-active,-1))
                for x,ref in zip(xs,refs):
                    for start,end in windows(m,im):
                        z=x[start:end];xx.copy_(z);g.replay();e=F.linear(z,packed)
                        target=ref[start:end].index_select(1,idx).contiguous()
                        bad+=bits_bad(e[:,:active].contiguous(),target)
                        graph_bad+=bits_bad(y[:,:active].contiguous(),target)
                        values+=im*active
            rec=dict(m=m,compute_m=im,capacity=cap,kernel_match=sig==full_sig,eager_bits_bad=bad,graph_bits_bad=graph_bad,tested_values=values,kernels=sig,qualified=sig==full_sig and bad==0 and graph_bad==0 and values>0)
            records.append(rec);progress(f'[batch native qualification] qualify M={m} computeM={im} cap={cap} match={rec["kernel_match"]} eager_bad={bad} graph_bad={graph_bad}/{values}')
            del g,y,packed
    return dict(m=m,stock_kernels=full_sig,records=records,native=[r['capacity'] for r in records if r['compute_m']==m and r['qualified']],m1=[r['capacity'] for r in records if r['compute_m']==1 and r['qualified']],note='Empirical synthetic eager/graph equality and exact CUDA kernel name identity; not an all-input proof.')
