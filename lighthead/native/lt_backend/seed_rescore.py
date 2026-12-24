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


from lighthead.bounds.directed.kernels import ad, au, md, mu, finite


@tr.jit
def _grouped_directed_seed(H,W,WN,HN,Ids,Lower,Upper,Bad,
                           N:tl.constexpr,D:tl.constexpr,S:tl.constexpr,
                           ACC:tl.constexpr,B:tl.constexpr,TILE:tl.constexpr,
                           ROW_BAD:tl.constexpr):
    row=tl.program_id(1)
    first=tl.program_id(0)*TILE
    j=tl.arange(0,B)
    # Reuse H across several vocabulary-weight reads. Keep the exact former
    # 1D directed reduction (same width and warp count), not a cross-seed dot.
    h=tl.load(H+row*D+j,j<D,0).to(tl.float32)
    hn=tl.load(HN+row)
    failed=tl.full((),False,tl.int1)
    for local in tl.static_range(TILE):
        i=first+local
        if i<S:
            r=tl.load(Ids+row*S+i).to(tl.int64)
            if (r>=0)&(r<N):
                w=tl.load(W+r*D+j,j<D,0).to(tl.float32)
                dl=tl.reduce(md(h,w),0,ad)
                du=tl.reduce(mu(h,w),0,au)
                e=mu(mu(hn,tl.load(WN+r)),ACC)
                l=ad(dl,-e).to(tl.float16,fp_downcast_rounding='rtne').to(tl.float32)
                u=au(du,e).to(tl.float16,fp_downcast_rounding='rtne').to(tl.float32)
                failed |= ~(finite(l)&finite(u)&(l<=u))
                tl.store(Lower+row*S+i,l)
                tl.store(Upper+row*S+i,u)
            else:
                failed |= tl.full((),True,tl.int1)
                tl.store(Lower+row*S+i,-float('inf'))
                tl.store(Upper+row*S+i,float('inf'))
    if failed:
        tl.atomic_or(Bad+(row if ROW_BAD else 0),1,sem='relaxed')


@tr.jit
def _finish_directed_seed(Seed,SL,SU,SV,T,SM,Bad,N:tl.constexpr,S:tl.constexpr,
                          K:tl.constexpr,B:tl.constexpr,KPtr=None,
                          DYNAMIC:tl.constexpr=False,ROW_BAD:tl.constexpr=False):
    row=tl.program_id(0)
    j=tl.arange(0,B);active=j<S
    key=tl.load(Seed+row*S+j,active,N).to(tl.int64)
    lo=tl.load(SL+row*S+j,active,-float('inf'))
    hi=tl.load(SU+row*S+j,active,float('inf'))
    valid=active&(key>=0)&(key<N)
    good=valid&(tl.abs(lo)<float('inf'))&(tl.abs(hi)<float('inf'))&(lo<=hi)
    ordered=tl.sort(tl.where(valid,key,N).to(tl.int32))
    prev=tl.gather(ordered,tl.maximum(j-1,0),axis=0)
    dup=(j>0)&(ordered<N)&(ordered==prev)
    ok=(tl.sum((active&~good).to(tl.int32),0)==0)&(tl.sum(dup.to(tl.int32),0)==0)
    lows=tl.sort(tl.where(good,lo,-float('inf')),descending=True)
    if DYNAMIC:
        k=tl.load(KPtr+row);ok=ok&(k>=1)&(k<=N)
        kth=tl.where(k>S,float('inf'),tl.max(tl.where(j==k-1,lows,-float('inf')),0))
    else:
        kth=tl.max(tl.where(j==K-1,lows,-float('inf')),0)
    # Not a native point value: poison rather than accidentally reuse in the
    # final sampler. Native M1 paths and audit never select directed mode.
    tl.store(SV+row*S+j,float('nan'),active)
    if ok:
        tl.store(T+row,kth);tl.store(SM+row*N+key,True,valid)
    else:
        tl.store(T+row,float('inf'));tl.atomic_or(Bad+(row if ROW_BAD else 0),1,sem='relaxed')


_GROUPED_UNAVAILABLE=set()


def directed_seed_bounds(x,w,seed,hn,wn,sv,sl,su,t,sm,bad,k,acc,*,runtime_k=None,rowwise=False):
    """Produce stock-rounded enclosing intervals, never approximate logits.

    Existing native_rows uses outward PTX products/sums and the stock FP32
    accumulation error allowance. This is valid for FP16 and the existing
    guarded BF16 domain; callers keep their existing precision/domain gate.
    """
    from lighthead.bounds.directed.kernels import native_rows
    m,d=x.shape;n=w.shape[0];s=seed.shape[1]
    from .seed_policy import directed_seed_tile
    tile=directed_seed_tile(m,d,fp16=x.dtype==torch.float16 and w.dtype==torch.float16)
    key=(str(x.device),m,d,s,tile,rowwise)
    if key in _GROUPED_UNAVAILABLE:tile=1
    if tile>1:
        try:
            _grouped_directed_seed[(tr.cdiv(s,tile),m)](
                x,w,wn,hn,seed,sl,su,bad,n,d,s,acc,
                tr.next_power_of_2(d),tile,rowwise,num_warps=4,enable_fp_fusion=False)
        except Exception as exc:
            # Compiler/resource rejection occurs before execution. Never
            # hide arbitrary CUDA launch or execution errors.
            if not any(cls.__name__ in ('CompilationError','OutOfResources') for cls in type(exc).__mro__):raise
            _GROUPED_UNAVAILABLE.add(key)
            print(f'[LightHead] directed seed tile={tile} M={m} unavailable: {exc}; retrying one seed/CTA',flush=True)
            tile=1
    if tile==1:
        native_rows[(s,m)](x,w,wn,hn,seed,seed,sm,sv,sl,su,bad,n,d,s,acc,
            tr.next_power_of_2(d),True,False,rowwise,num_warps=4,enable_fp_fusion=False)
    _finish_directed_seed[(m,)](seed,sl,su,sv,t,sm,bad,n,s,k,tr.next_power_of_2(max(2,s)),
        runtime_k if runtime_k is not None else seed,runtime_k is not None,rowwise,
        num_warps=4,enable_fp_fusion=False)
