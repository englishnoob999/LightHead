"""Batched two-level exact selection on rounded FP16 coarse scores.

Humming still emits the complete coarse logits (screening consumes them).
A tile ranks FP16 bit patterns plus local token ID in a 32-bit key; only
its top ceil_pow2(S) records are exported as globally ordered 64-bit keys.
Any global top-S item must occur in its tile's local top-S. Score ties use
the lower vocabulary ID, not the unspecified torch.topk tie order.
Nonfinite scores mark the row invalid; the existing rescue remains authoritative.
"""
import torch
import triton as tr
import triton.language as tl


@tr.jit
def _tile_topk(Y,Keys,Bad,N:tl.constexpr,B:tl.constexpr,LOG_B:tl.constexpr,
               K2:tl.constexpr,NT:tl.constexpr,HAS_TOPK:tl.constexpr):
    tile=tl.program_id(0);row=tl.program_id(1)
    j=tl.arange(0,B)
    ids=tile*B+j
    active=ids<N
    v=tl.load(Y+row*N+ids,active,-float('inf'))
    bits=v.to(tl.uint16,bitcast=True).to(tl.int32)
    magnitude=bits&32767
    invalid=active&(magnitude>=31744)
    if tl.sum(invalid.to(tl.int32),0)>0:
        tl.atomic_or(Bad+row,1,sem='relaxed')
    # Canonicalize signed zero; map NaN to -inf for defined, in-range
    # seed IDs even on a row which is subsequently sent to Native rescue.
    bits=tl.where(magnitude==0,0,tl.where(magnitude>31744,64512,bits))
    rank=tl.where((bits&32768)!=0,65535^bits,bits^32768)
    key=tl.where(active,(rank<<LOG_B)|(B-1-j),0)
    if K2==1:
        # Some Triton versions lower topk(k=1) to a scalar and then fail
        # in the final reshape. A max reduction has the identical key order.
        chosen=tl.full((1,),0,tl.int32)+tl.max(key,axis=0)
    elif HAS_TOPK:
        chosen=tl.topk(key,K2)
    else:
        chosen=tl.gather(tl.sort(key,descending=True),tl.arange(0,K2),axis=0)
    local=B-1-(chosen&(B-1))
    token=tile*B+local
    # All real scores, even -inf, have a strictly positive rank.
    global_key=((chosen>>LOG_B).to(tl.int64)<<32)|(4294967295-token.to(tl.int64))
    global_key=tl.where(chosen>0,global_key,-1)
    k=tl.arange(0,K2)
    tl.store(Keys+(row*NT+tile)*K2+k,global_key)


@tr.jit
def _decode(Keys,Ids,S:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0);j=tl.arange(0,B)
    key=tl.load(Keys+row*S+j,j<S,0)
    tl.store(Ids+row*S+j,4294967295-(key&4294967295),j<S)


def tiled_seed_ids(y,s,bad,*,tile=1024):
    m,n=y.shape
    if (y.dtype!=torch.float16 or not y.is_contiguous() or not y.is_cuda
            or bad.shape!=(m,) or bad.dtype!=torch.int32 or bad.device!=y.device
            or not 1<=s<=min(256,n) or tile not in (512,1024,2048) or s>tile
            or n>=2**31):
        raise ValueError('tiled seed requires contiguous rowwise FP16 scores and valid geometry')
    k2=tr.next_power_of_2(s)
    nt=tr.cdiv(n,tile)
    keys=torch.empty((m,nt*k2),device=y.device,dtype=torch.int64)
    _tile_topk[(nt,m)](y,keys,bad,n,tile,tile.bit_length()-1,k2,nt,
        hasattr(tl,'topk'),num_warps=4 if tile<=1024 else 8)
    # Only tile winners are ranked globally. Ties remain deterministic
    # because the token ID is already included in the integer key.
    selected=keys.topk(s,dim=1).values
    result=torch.empty((m,s),device=y.device,dtype=torch.int64)
    _decode[(m,)](selected,result,s,k2,num_warps=1)
    return result
