"""Ordinary stochastic TP1: exact row-local packets + unresolved Native union.

A successful direct row has every possible top-k logit's certified stock
FP16 bits, including all cutoff ties. A rejected row uses the existing
qualified Native geometry; the union does not include the direct rows.
The ordinary compact sampler retains its own certificate and Stock fallback.
"""
import torch
import triton as tr
import triton.language as tl

from .stochastic_direct import direct_pack
from lighthead.bounds.screening.sparse_union import compact as sparse_union,enabled as sparse_union_enabled
from lighthead.bounds.screening.kernels import union_compact


@tr.jit
def _install(Keys, Raw, RowBad, OutKeys, OutValues,
             N:tl.constexpr, C:tl.constexpr, DC:tl.constexpr, B:tl.constexpr):
    r=tl.program_id(0)
    i=tl.arange(0,B)
    ok=tl.load(RowBad+r)==0
    valid=ok&(i<DC)
    keys=tl.load(Keys+r*DC+i,valid,N)
    values=tl.load(Raw+r*DC+i,valid,-float('inf'))
    tl.store(OutKeys+r*C+i,keys,i<C)
    tl.store(OutValues+r*C+i,values,i<C)


@tr.jit
def _merge_native(Ids,Count,V,Mask,Pending,Expected,Keys,Values,Bad,
                  N:tl.constexpr,C:tl.constexpr,B:tl.constexpr):
    r=tl.program_id(0)
    if tl.load(Pending+r):
        i=tl.arange(0,B)
        count=tl.load(Count)
        active=(i<C)&(i<count)&(count>0)&(count<=C)
        key=tl.load(Ids+i,active,N).to(tl.int64)
        valid=active&(key>=0)&(key<N)
        keep=valid&tl.load(Mask+r*N+key,valid,False)
        value=tl.load(V+r*C+i,keep,-float('inf')).to(tl.float32)
        good=keep&(tl.abs(value)<float('inf'))
        if (tl.sum(good.to(tl.int32),0)!=tl.load(Expected+r))| (tl.sum((active&~valid).to(tl.int32),0)!=0):
            tl.atomic_or(Bad,1,sem='relaxed')
        tl.store(Keys+r*C+i,tl.where(good,key,N),i<C)
        tl.store(Values+r*C+i,tl.where(good,value,-float('inf')),i<C)


@tr.jit
def _account(DirectBad,Active,Good,Stats,ActualM,M:tl.constexpr,B:tl.constexpr,
             STRIDE:tl.constexpr,DrawRoute=None):
    r=tl.arange(0,B)
    active=tl.load(Active+r,r<M,False)
    direct=tl.load(DirectBad+r,r<M,1)==0
    offset=tl.load(ActualM)*STRIDE if ActualM is not None else 0
    if tl.load(Good):
        used=tl.full((),True,tl.int1)
        if DrawRoute is not None:
            route=tl.load(DrawRoute)
            used=(route==0)|(route==1)|(route==5)
        tl.atomic_add(Stats+offset+7,tl.sum((active&direct&used).to(tl.int64),0),sem='relaxed')
        tl.atomic_add(Stats+offset+8,tl.sum((active&~direct).to(tl.int64),0),sem='relaxed')


def execute_exact_direct(path,state,bad,if_body):
    """Rescore certified rows directly; recompute only unresolved candidate unions.

    The surrounding screening uses one batch-level failure flag. Expanding it
    to per-row flags does not weaken it. Inactive padding rows are excluded.
    The existing full-stock route still handles an invalid screen, a union
    overflow, or a sampling certificate failure.
    """
    x,h=path.x,path.head
    m,d=x.shape
    n,c,s=h.n,path.capmax,path.seed_count
    dev=x.device
    keys,values=path._keys[c],path._values[c]
    dc=min(c,max(128,s))
    active=(torch.arange(m,device=dev)<path.active_m if path.active_m is not None
            else torch.ones(m,device=dev,dtype=torch.bool))
    # validate_meta independently verifies terminal+seeds against mask count.
    expected=state['terminal']+s
    screen_bad=torch.where(active,bad.reshape(1).expand(m),1).contiguous()
    rows={**state,'bad':screen_bad,'counts':expected}
    from .seed_policy import resolve_seed_mode
    directed=resolve_seed_mode(getattr(h,'performance_seed_mode','native'),m)=='directed'
    token_only=getattr(path,'direct_token',False)
    if token_only:
        from .stochastic_token import direct_tokens
        done,tokens=direct_tokens(path,rows,if_body,dc,reuse_seed_bounds=directed)
        direct_bad=(~done).to(torch.int32)
        # Completed rows deliberately have no logit packet. Only unresolved
        # rows may enter the conventional compact sampler or Native union.
        keys.fill_(n);values.fill_(-torch.inf)
    else:
        direct_keys=torch.empty((m,dc),device=dev,dtype=torch.int32)
        direct_values=torch.empty((m,dc),device=dev,dtype=x.dtype)
        direct_bad=torch.empty_like(screen_bad)
        emitted=torch.empty_like(expected)
        direct_pack(path,rows,if_body,direct_keys,direct_values,direct_bad,dc,
                    emitted_count=emitted,top_k=path.sampler.K,reuse_seed_bounds=directed)
        _install[(m,)](direct_keys,direct_values,direct_bad,keys,values,n,c,dc,
                       tr.next_power_of_2(c),num_warps=4)
    pending=active&(direct_bad!=0)
    eligible=(bad[0]==0)&~path.force&path.enabled[0]
    needs_rescue=pending.any()&eligible
    ui=torch.empty(c,device=dev,dtype=torch.int32)
    uc=torch.zeros(1,device=dev,dtype=torch.int32)
    union_bad=torch.zeros_like(uc)
    def union():
        if sparse_union_enabled() and getattr(h,'sparse_initial_store',False):
            sparse_union(state,ui,uc,union_bad,n,m,c,path.active_m,rows=pending)
        else:
            rb=tr.next_power_of_2(m);vb=min(64,4096//rb) if m>16 else 256
            groups=torch.where(pending,0,-1).to(torch.int32)
            union_compact[(tr.cdiv(n,vb),)](state['mask'],ui,uc,union_bad,n,m,rb,c,vb,
                 groups,0,path.active_m,num_warps=4)
    if_body(needs_rescue,union)
    rescue_ok=needs_rescue&(uc[0]>0)&(uc[0]<=c)&(union_bad[0]==0)
    def native():
        # Preserve original M and the independently qualified Native descriptor.
        v=h.native_linear(x,path.gather(ui,uc,c,union_bad))
        _merge_native[(m,)](ui,uc,v,state['mask'],pending,expected,keys,values,union_bad,
                            n,c,tr.next_power_of_2(c),num_warps=4)
    if_body(rescue_ok,native)
    good=eligible&(~needs_rescue|(rescue_ok&(union_bad[0]==0)))
    if hasattr(path,'stats_buffer'):
        if token_only:
            # Final direct-use accounting waits for sampler rescue/fallback.
            path.direct_stats=(direct_bad,active,good)
        else:
            _account[(1,)](direct_bad,active,good,path.stats_buffer,path.stats_m,m,
                           tr.next_power_of_2(m),path.stats_width,num_warps=1)
    path.route.copy_(good.to(torch.int32))
    path.used_capacity[0].copy_(torch.where(good,c,0))
    path.packed_ids=ui
    if token_only:
        # An invalid union forces the original Stock batch, including any
        # previously certified row. Never treat a stale certificate as live.
        path.sampler.direct_done=done&active&good
        path.sampler.direct_tokens=tokens
        path.packed_count=uc
    else:
        path.packed_count=torch.maximum(uc,emitted.max().reshape(1))
    return path.packed_count


def account_token_routes(path):
    """Count only certified tokens actually returned, not later Stock draws."""
    direct_bad,active,good=path.direct_stats
    _account[(1,)](direct_bad,active,good,path.stats_buffer,path.stats_m,path.m,
                   tr.next_power_of_2(path.m),path.stats_width,path.sampler.route,num_warps=1)
