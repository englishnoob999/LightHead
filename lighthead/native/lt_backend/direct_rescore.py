"""Experimental TP1 final projection without a cross-query union.

Keep every validated seed and terminal candidate, including cutoff ties. Short
lists fuse their final dot products and compact output. Longer lists tile the
same FP32 reductions, writing directly to the existing sampler buffers.
Any malformed or over-capacity active row takes the existing Stock fallback.
"""
import torch
import triton as tr
import triton.language as tl

from lighthead.kernels.direct_rescore import terminal_dot


@tr.jit
def _store_candidates(Keys,Values,Mask,Bad,row,slot,ids,values,active,
                      N:tl.constexpr,C:tl.constexpr):
    valid=active&(ids>=0)&(ids<N)
    keep=valid&tl.load(Mask+row*N+ids,valid,False)
    rounded=values.to(tl.float16,fp_downcast_rounding='rtne')
    good=keep&(tl.abs(rounded.to(tl.float32))<float('inf'))
    if tl.sum((active&~good).to(tl.int32),0)>0:
        tl.atomic_or(Bad,1,sem='relaxed')
    tl.store(Keys+row*C+slot,tl.where(good,ids,N),active)
    tl.store(Values+row*C+slot,tl.where(good,rounded,-float('inf')),active)


@tr.jit
def fused_short_pack(X,Weight,Seed,SeedValues,Terminal,Count,Mask,Force,
                     Keys,Values,Bad,N:tl.constexpr,D:tl.constexpr,
                     S:tl.constexpr,C:tl.constexpr,BD:tl.constexpr,
                     SB:tl.constexpr,B:tl.constexpr,T:tl.constexpr,ActualM=None):
    row=tl.program_id(0)
    live=True if ActualM is None else row<tl.load(ActualM)
    count=tl.load(Count+row)
    columns=tl.arange(0,B)
    if live&~tl.load(Force)&(count>=0)&(count<=N)&(count+S<=C):
        seeds=tl.arange(0,SB)
        ids=tl.load(Seed+row*S+seeds,seeds<S,-1).to(tl.int64)
        vals=tl.load(SeedValues+row*S+seeds,seeds<S,0.)
        _store_candidates(Keys,Values,Mask,Bad,row,seeds,ids,vals,seeds<S,N,C)
        # Padding slots are disjoint from both the seed and terminal stores.
        tl.store(Keys+row*C+columns,N,(columns>=S+count)&(columns<C))
        tl.store(Values+row*C+columns,-float('inf'),(columns>=S+count)&(columns<C))
        if (count>0)&(count<=T):
            d=tl.arange(0,BD)
            slots=tl.arange(0,T)
            x=tl.load(X+row*D+d,d<D,0).to(tl.float32)
            key,valid,z=terminal_dot(Weight,Terminal,row,slots,count,x,d,N,D)
            _store_candidates(Keys,Values,Mask,Bad,row,S+slots,key,z,slots<count,N,C)
    else:
        tl.store(Keys+row*C+columns,N,columns<C)
        tl.store(Values+row*C+columns,-float('inf'),columns<C)
        if live&~tl.load(Force):
            tl.atomic_or(Bad,1,sem='relaxed')


@tr.jit
def plan_tiled(Count,Bad,Force,Enabled,Flag,Maximum,
               M:tl.constexpr,N:tl.constexpr,S:tl.constexpr,C:tl.constexpr,
               T:tl.constexpr,B:tl.constexpr,ActualM=None):
    r=tl.arange(0,B)
    live=r<M
    if ActualM is not None:live=live&(r<tl.load(ActualM))
    count=tl.load(Count+r,live,0)
    maximum=tl.max(tl.where(live,tl.maximum(0,tl.minimum(count,N))+S,0),0)
    tl.store(Maximum,maximum)
    long=tl.sum((live&(count>T)&(count+S<=C)).to(tl.int32),0)>0
    tl.store(Flag,long&(tl.load(Bad)==0)&~tl.load(Force)&tl.load(Enabled))


@tr.jit
def tiled_pack(X,Weight,Terminal,Count,Mask,Keys,Values,Bad,
               N:tl.constexpr,D:tl.constexpr,S:tl.constexpr,C:tl.constexpr,
               BD:tl.constexpr,T:tl.constexpr,SHORT:tl.constexpr,CTA:tl.constexpr,
               ActualM=None):
    row=tl.program_id(1)
    pid=tl.program_id(0)
    live=True if ActualM is None else row<tl.load(ActualM)
    count=tl.load(Count+row)
    if live&(count>SHORT)&(count<=N)&(count+S<=C)&(pid*T<count):
        d=tl.arange(0,BD)
        u=tl.arange(0,T)
        x=tl.load(X+row*D+d,d<D,0).to(tl.float32)
        for start in range(pid*T,count,CTA*T):
            slot=start+u
            key,valid,z=terminal_dot(Weight,Terminal,row,slot,count,x,d,N,D)
            _store_candidates(Keys,Values,Mask,Bad,row,S+slot,key,z,slot<count,N,C)


def execute_direct(path,state,bad,if_body):
    """Return maximum per-query candidate count for existing route accounting."""
    x,h=path.x,path.head
    m,d=x.shape
    n,c,s=h.n,path.capmax,path.seed_count
    keys,values=path._keys[c],path._values[c]
    bd=tr.next_power_of_2(d)
    short=min(8,max(1,16384//bd))
    tile=min(4,max(1,16384//bd))
    cta=min(8,tr.cdiv(c,tile))
    fused_short_pack[(m,)](x,h.w,state['seed'],state['seed_values'],
        state['terminal_ids'],state['terminal'],state['mask'],path.force,
        keys,values,bad,n,d,s,c,bd,tr.next_power_of_2(s),tr.next_power_of_2(c),short,
        path.active_m,num_warps=8 if bd*short>=8192 else 4,enable_fp_fusion=False)
    flag=torch.empty((),device=x.device,dtype=torch.bool)
    maximum=torch.empty(1,device=x.device,dtype=torch.int32)
    plan_tiled[(1,)](state['terminal'],bad,path.force,path.enabled,flag,maximum,
        m,n,s,c,short,tr.next_power_of_2(m),path.active_m,num_warps=1)

    def long_lists():
        tiled_pack[(cta,m)](x,h.w,state['terminal_ids'],state['terminal'],state['mask'],
            keys,values,bad,n,d,s,c,bd,tile,short,cta,path.active_m,
            num_warps=8 if bd*tile>=8192 else 4,enable_fp_fusion=False)
    if_body(flag,long_lists)
    good=(bad[0]==0)&~path.force&path.enabled[0]
    path.route.copy_(good.to(torch.int32))
    path.used_capacity[0].copy_(torch.where(good,c,0))
    path.packed_count=maximum
    return maximum
