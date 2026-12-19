"""Experimental TP2 row-local seed projection, without a gathered weight GEMM.

FP16 inputs, FP32 multiplication and reduction, one final RN-even FP16
rounding. A split-K variant returns FP32 partials that the seed interval
kernel reduces and rounds once. The existing outward seed bound is retained.
"""
import torch
import triton as tr
import triton.language as tl


@tr.jit
def _seed_dot(H,W,Seed,Y,N:tl.constexpr,D:tl.constexpr,S:tl.constexpr,
              T:tl.constexpr,BD:tl.constexpr,PARTS:tl.constexpr,PARTIAL:tl.constexpr):
    tile=tl.program_id(0);row=tl.program_id(1);part=tl.program_id(2)
    slot=tile*T+tl.arange(0,T);d=part*BD+tl.arange(0,BD)
    key=tl.load(Seed+row*S+slot,slot<S,-1).to(tl.int64)
    valid=(slot<S)&(key>=0)&(key<N)
    h=tl.load(H+row*D+d,d<D,0).to(tl.float32)
    w=tl.load(W+key[:,None]*D+d[None,:],valid[:,None]&(d[None,:]<D),0).to(tl.float32)
    z=tl.sum(h[None,:]*w,axis=1)
    if PARTIAL:
        # Store every split, including zero-masked padded K splits. FP16
        # rounding is delayed until the final inter-split reduction.
        tl.store(Y+(row*S+slot)*PARTS+part,z,slot<S)
    else:
        tl.store(Y+row*S+slot,z.to(tl.float16,fp_downcast_rounding='rtne'),slot<S)


def seed_rescore(x,w,seed,mode):
    """Return (scores_or_partials, layout, parts).

    layout 1: contiguous (M,S) half scores; layout 2: contiguous
    (M,S,parts) float32 partials. No CPU predicate or dynamic output size.
    Fixed tiles are experiments, not a shape autotune.
    """
    m,d=x.shape;n,wd=w.shape
    s=seed.shape[1]
    if (mode not in ('rowwise','rowwise_splitk') or x.dtype!=torch.float16
            or w.dtype!=x.dtype or wd!=d or seed.shape[0]!=m
            or seed.dtype not in (torch.int32,torch.int64)
            or not 1<=s<=min(n,256)
            or x.device!=w.device or x.device!=seed.device
            or not (x.is_contiguous() and w.is_contiguous() and seed.is_contiguous())):
        raise ValueError('rowwise seed projection requires contiguous FP16 geometry')
    if mode=='rowwise':
        bd=tr.next_power_of_2(d)
        tile=min(4,max(1,16384//bd))
        out=torch.empty((m,s),device=x.device,dtype=torch.float16)
        _seed_dot[(tr.cdiv(s,tile),m,1)](x,w,seed,out,n,d,s,tile,bd,1,False,
            num_warps=8 if bd*tile>=8192 else 4,enable_fp_fusion=False)
        return out,1,1
    bd=min(1024,tr.next_power_of_2(d))
    tile=4
    parts=tr.next_power_of_2(tr.cdiv(d,bd))
    out=torch.empty((m,s,parts),device=x.device,dtype=torch.float32)
    _seed_dot[(tr.cdiv(s,tile),m,parts)](x,w,seed,out,n,d,s,tile,bd,parts,True,
        num_warps=4,enable_fp_fusion=False)
    return out,2,parts
