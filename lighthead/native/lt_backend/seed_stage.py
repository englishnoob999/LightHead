"""Shared seed selection and projection stage for fixed/dynamic head captures.

No new graph nodes: each former route retains its original kernel signature,
native shape, rowwise bad flags, event markers, and explicit backend policy.
Only the host-side capture orchestration and buffer allocation are shared.
"""
import torch
import triton as tr
from lighthead.data.captures.selection import select_seed
from lighthead.kernels.seed_gather.kernels import seed_gather
from lighthead.core.metadata.kernels import seed_interval


def select_seed_ids(head,y,m,seed_count,*,selector='native',bad=None):
    if selector=='tiled':
        from .tiled_seed import tiled_seed_ids
        return tiled_seed_ids(y,seed_count,bad)
    if selector in ('tile_max','tile_max2','tile_max4'):
        from .tile_max_seed import tile_max_seed_ids
        return tile_max_seed_ids(y,seed_count,bad,per_tile={'tile_max':1,'tile_max2':2,'tile_max4':4}[selector])
    if selector!='native':raise ValueError('unknown seed selector')
    # Preserve hierarchical M1 and native 16-bit topk for all other shapes.
    return (select_seed(y.flatten().float(),seed_count,'hierarchical')[None,:]
            if m==1 and head.seed_backend=='hierarchical'
            else y.topk(seed_count,dim=1).indices).contiguous()


def project_seed_bounds(head,x,seed,hn,bad,seed_capacity,seed_count,seed_mode,*,
                        dynamic=False,rows_per_seed_gemm=None,runtime_k=None,rowwise=False,
                        profile=None,seed_events=None):
    m,d=x.shape;n=head.n;dev=x.device;db=tr.next_power_of_2(d)
    sv=torch.empty((m,seed_count),device=dev,dtype=torch.float32);sl=torch.empty_like(sv);su=torch.empty_like(sv)
    t=torch.empty(m,device=dev,dtype=torch.float32);sm=head.dense_mask('seed_mask',m,n,dev,clear=True)
    sw=values=None
    if dynamic:
        if seed_events is not None:seed_events[0].record()
        if seed_mode=='native':
            sw=head.seed_weights(seed_capacity,d,x)
            for start in range(0,m,rows_per_seed_gemm):
                stop=min(start+rows_per_seed_gemm,m)
                seed_gather[(seed_capacity,)](head.w,seed[start:stop],sw,n,d,(stop-start)*seed_count,db,num_warps=4)
                # Preserve the original M and its qualified descriptor. Split
                # only the weight columns used by each subset of seed rows.
                values=head.native_linear(x,sw)
                if seed_events is not None:seed_events[1].record()
                seed_interval[(stop-start,)](
                    values,seed,hn,head.wn,sv,sl,su,t,sm,bad,n,seed_count,seed_capacity,
                    head.sample_k,head.acc,tr.next_power_of_2(max(2,seed_count)),
                    runtime_k if runtime_k is not None else seed,runtime_k is not None,
                    rowwise,start,num_warps=4,enable_fp_fusion=False,
                )
        elif seed_mode=='directed':
            from .seed_rescore import directed_seed_bounds
            directed_seed_bounds(x,head.w,seed,hn,head.wn,sv,sl,su,t,sm,bad,head.sample_k,head.acc,runtime_k=runtime_k,rowwise=rowwise)
            if seed_events is not None:seed_events[1].record()
        else:
            from .seed_rescore import seed_rescore
            values,layout,parts=seed_rescore(x,head.w,seed,seed_mode)
            if seed_events is not None:seed_events[1].record()
            # No gathered W buffer or cross-query output. The split-K
            # reduction and single FP16 rounding happen in seed_interval.
            seed_interval[(m,)](
                values,seed,hn,head.wn,sv,sl,su,t,sm,bad,n,seed_count,seed_count,
                head.sample_k,head.acc,tr.next_power_of_2(max(2,seed_count)),
                runtime_k if runtime_k is not None else seed,runtime_k is not None,
                True,0,layout,parts,num_warps=4,enable_fp_fusion=False,
            )
        if seed_events is not None:seed_events[2].record()
    else:
        if seed_mode=='directed':
            from .seed_rescore import directed_seed_bounds
            directed_seed_bounds(x,head.w,seed,hn,head.wn,sv,sl,su,t,sm,bad,head.sample_k,head.acc)
            if profile:
                profile.mark('seed_gather_end');profile.mark('seed_gemm_end')
        else:
            sw=head.seed_weights(seed_capacity,d,x)
            seed_gather[(seed_capacity,)](head.w,seed,sw,n,d,m*seed_count,db,num_warps=4)
            if profile:profile.mark('seed_gather_end')
            values=head.native_linear(x,sw)
            if profile:profile.mark('seed_gemm_end')
            seed_interval[(m,)](values,seed,hn,head.wn,sv,sl,su,t,sm,bad,n,seed_count,seed_capacity,head.sample_k,head.acc,tr.next_power_of_2(max(2,seed_count)),num_warps=4,enable_fp_fusion=False)
    # Preserve the original lifetime of gathered weights and projected
    # seed values across the subsequent candidate/refinement construction.
    return sv,sl,su,t,sm,(sw,values)


def finalize_seed_cutoff(head,t,bad,domain_bad,threshold_reduce=None):
    if domain_bad is not None:bad.bitwise_or_(domain_bad.to(bad.dtype))
    if getattr(head,'softcap',None) is not None:
        # Widen the raw lower bound before the unconditional TP MAX.
        t.copy_(head.softcap.widen(t))
    if threshold_reduce is not None:threshold_reduce(t,bad)
