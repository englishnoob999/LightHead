"""Exact full-vocabulary 16-bit Top-k without an ATen/CUB Top-k graph node.

All ranks are integer orders of the *stored* FP16/BF16 scores. No rounding,
approximate pruning, or floating point reductions occur. Equal scores use
ascending token ID; signed zeros share the same rank. Invalid scores never
produce a valid ID. A caller must retain its existing full-row validity
and boundary-tie checks (the packet does not represent all cutoff ties).
"""
import torch
import triton as tr
import triton.language as tl
from lighthead.sampling.kernels import merge_seed


@tr.jit
def _tile(Z,Y,N:tl.constexpr,B:tl.constexpr,LOG_B:tl.constexpr,
          K2:tl.constexpr,NT:tl.constexpr,INF_BITS:tl.constexpr,HAS_TOPK:tl.constexpr):
    tile=tl.program_id(0)
    row=tl.program_id(1)
    j=tl.arange(0,B)
    ids=tile*B+j
    v=tl.load(Z+row*N+ids,ids<N,0)
    raw=v.to(tl.uint16,bitcast=True).to(tl.int32)
    mag=raw&32767
    finite=(ids<N)&(mag<INF_BITS)
    raw=tl.where(mag==0,0,raw)
    rank=tl.where((raw&32768)!=0,raw^65535,raw^32768)
    # Local token index breaks ties; 16+LOG_B bits fit signed int32.
    key=tl.where(finite,(rank<<LOG_B)|(B-1-j),0)
    if K2==1:
        chosen=tl.full((1,),0,tl.int32)+tl.max(key,axis=0)
    elif HAS_TOPK:
        chosen=tl.topk(key,K2)
    else:
        chosen=tl.gather(tl.sort(key,descending=True),tl.arange(0,K2),axis=0)
    token=tile*B+B-1-(chosen&(B-1))
    global_key=((chosen>>LOG_B).to(tl.int64)<<32)|(4294967295-token.to(tl.int64))
    global_key=tl.where(chosen>0,global_key,-1)
    tl.store(Y+(row*NT+tile)*K2+tl.arange(0,K2),global_key)


@tr.jit
def _decode(Z,Keys,Values,Ids,N:tl.constexpr,K:tl.constexpr,K2:tl.constexpr):
    row=tl.program_id(0)
    j=tl.arange(0,K2)
    key=tl.load(Keys+row*K2+j)
    ids=4294967295-(key&4294967295)
    present=(key>=0)&(ids<N)
    # Gather original stored bits; never regenerate a value from its rank.
    v=tl.load(Z+row*N+ids,present,-float('inf'))
    tl.store(Values+row*K+j,v,j<K)
    tl.store(Ids+row*K+j,tl.where(present,ids,N),j<K)


def dense_topk(z,k):
    """Return (values, int64 IDs) in exact descending score / ascending ID order.

    Nonfinite scores are omitted. Missing slots carry (-inf, N); the caller
    must independently reject a row containing nonfinite logits. Intended for
    graph-captured fallback paths, not the primary sampling algorithm.
    """
    if z.ndim!=2 or not z.is_cuda or not z.is_contiguous() or z.dtype not in (torch.float16,torch.bfloat16):
        raise ValueError('dense Top-k requires contiguous CUDA FP16/BF16 logits')
    m,n=z.shape
    if not m or not 1<=k<=min(n,256) or n>=2**31:
        raise ValueError('dense Top-k supports 1..256 candidates and int32 vocabulary IDs')
    k2=tr.next_power_of_2(k)
    tile=1024
    nt=tr.cdiv(n,tile)
    keys=torch.empty((m,nt*k2),device=z.device,dtype=torch.int64)
    _tile[(nt,m)](z,keys,n,tile,10,k2,nt,
        0x7f80 if z.dtype==torch.bfloat16 else 0x7c00,hasattr(tl,'topk'),num_warps=4)
    # Global exactness: an item outside the top K2 of its own group
    # cannot enter the global top K2. Each merge combines complete disjoint
    # groups, retaining K2, until only one group remains.
    while nt>1:
        length=nt*k2
        groups=min(tr.next_power_of_2(nt),max(2,1024//k2))
        block=groups*k2
        nxt=tr.cdiv(nt,groups)
        out=torch.empty((m,nxt*k2),device=z.device,dtype=torch.int64)
        merge_seed[(nxt,m)](keys,out,length,nxt,k2,block,False,num_warps=4)
        keys=out
        nt=nxt
    values=torch.empty((m,k),device=z.device,dtype=z.dtype)
    ids=torch.empty((m,k),device=z.device,dtype=torch.int64)
    _decode[(m,)](z,keys,values,ids,n,k,k2,num_warps=4 if k2>64 else 1)
    return values,ids


def qualify_dense_topk(n,k,dtype,device):
    """Check exact selected IDs/values, including cutoff ties, on real geometry.

    Stable full sort is *startup only* and is never captured inside a CUDA IF.
    """
    ids=torch.arange(n,device=device,dtype=torch.int64)
    # Two rows, frequent exact ties distributed across tile/merge boundaries.
    a=((ids*1171+17)%4093-2046).to(torch.float32)/17
    b=((ids*971+7)%31-15).to(torch.float32)
    z=torch.stack((a,b)).to(dtype).contiguous()
    values,selected=dense_topk(z,k)
    ref=torch.argsort(z,dim=1,descending=True,stable=True)[:,:k]
    return torch.equal(selected,ref) and torch.equal(values,z.gather(1,ref))
