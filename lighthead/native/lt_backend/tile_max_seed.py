"""Experimental diversified seed hints: one to four maxima per vocabulary tile.

Humming's public projection interface still writes the full logits, needed
by the certificate. This is a post-GEMM pilot of the tile-max epilogue policy,
not an integrated Humming epilogue. No global full-vocabulary sort is used.
A seed is a hint, not a proof: downstream native projection constructs actual
lower endpoints and screens every omitted vocabulary ID conservatively.
"""
import torch
import triton as tr
import triton.language as tl
from .tiled_seed import _decode


@tr.jit
def _tile_max(Y,Keys,Bad,N:tl.constexpr,B:tl.constexpr,LOG_B:tl.constexpr,
              NT:tl.constexpr,G:tl.constexpr,R:tl.constexpr):
    row=tl.program_id(1)
    tile=tl.program_id(0)*G+tl.arange(0,G)
    j=tl.arange(0,B)
    ids=tile[:,None]*B+j[None,:]
    active=ids<N
    v=tl.load(Y+row*N+ids,active,-float('inf'))
    bits=v.to(tl.uint16,bitcast=True).to(tl.int32)
    mag=bits&32767
    invalid=active&(mag>=31744)
    if tl.sum(tl.sum(invalid.to(tl.int32),1),0)>0:
        tl.atomic_or(Bad+row,1,sem='relaxed')
    bits=tl.where(mag==0,0,tl.where(mag>31744,64512,bits))
    rank=tl.where((bits&32768)!=0,65535^bits,bits^32768)
    # Local unique score+index order, including negative scores and ties.
    key=tl.where(active,(rank<<LOG_B)|(B-1-j[None,:]),0)
    # A short repeated max, not a full vector sort. A selected key is
    # unique inside a tile, so masking it cannot remove a tied neighbor.
    for r in tl.static_range(R):
        win=tl.max(key,1)
        token=tile*B+B-1-(win&(B-1))
        global_key=((win>>LOG_B).to(tl.int64)<<32)|(4294967295-token.to(tl.int64))
        tl.store(Keys+(row*NT+tile)*R+r,tl.where(win>0,global_key,-1),tile<NT)
        key=tl.where(key==win[:,None],0,key)


def tile_max_seed_ids(y,s,bad,*,tile=128,per_tile=1):
    m,n=y.shape
    if (y.dtype!=torch.float16 or not y.is_contiguous() or not y.is_cuda
            or bad.shape!=(m,) or bad.dtype!=torch.int32 or bad.device!=y.device
            or tile not in (64,128,256) or per_tile not in (1,2,4)
            or not 1<=s<=min(256,(n//tile)*per_tile+min(n%tile,per_tile))
            or n>=2**31):
        raise ValueError('tile-max seed requires FP16 and at least S valid tile winners')
    nt=tr.cdiv(n,tile);g=2048//tile
    keys=torch.empty((m,nt*per_tile),device=y.device,dtype=torch.int64)
    _tile_max[(tr.cdiv(nt,g),m)](y,keys,bad,n,tile,tile.bit_length()-1,nt,g,per_tile,num_warps=4)
    chosen=keys.topk(s,dim=1).values
    result=torch.empty((m,s),device=y.device,dtype=torch.int64)
    _decode[(m,)](chosen,result,s,tr.next_power_of_2(s),num_warps=1)
    return result
