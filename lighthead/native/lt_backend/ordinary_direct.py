"""Ordinary stochastic TP1: direct certificates + unresolved Native union.

A successful direct row has a certified final token (or exact packet in the
legacy experiment). A rejected row uses qualified same-M Native geometry;
the smallest qualified column capacity is selected for the unresolved union.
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
def _plan_native(Count,Bad,Needs,Flags,Chosen,Ready,CAPS:tl.constexpr):
    count=tl.load(Count)
    valid=tl.load(Needs)&(tl.load(Bad)==0)&(count>0)
    chosen=tl.full((),0,tl.int32)
    for i in tl.static_range(len(CAPS)):
        take=valid&(chosen==0)&(count<=CAPS[i])
        tl.store(Flags+i,take)
        chosen=tl.where(take,CAPS[i],chosen)
    tl.store(Chosen,chosen)
    tl.store(Ready,chosen>0)


@tr.jit
def _merge_native(Ids,Count,V,Mask,Pending,Expected,Keys,Values,Bad,Flag,
                  N:tl.constexpr,C:tl.constexpr,VC:tl.constexpr,B:tl.constexpr):
    r=tl.program_id(0)
    # During eager warmup every child runs. In capture/replay only the
    # selected child writes a packet; no unselected small shape may set Bad.
    if tl.load(Flag)&tl.load(Pending+r):
        i=tl.arange(0,B)
        count=tl.load(Count)
        active=(i<VC)&(i<count)&(count>0)&(count<=VC)
        key=tl.load(Ids+i,active,N).to(tl.int64)
        valid=active&(key>=0)&(key<N)
        keep=valid&tl.load(Mask+r*N+key,valid,False)
        value=tl.load(V+r*VC+i,keep,-float('inf')).to(tl.float32)
        good=keep&(tl.abs(value)<float('inf'))
        if (tl.sum(good.to(tl.int32),0)!=tl.load(Expected+r))| (tl.sum((active&~valid).to(tl.int32),0)!=0):
            tl.atomic_or(Bad,1,sem='relaxed')
        tl.store(Keys+r*C+i,tl.where(good,key,N),i<VC)
        tl.store(Values+r*C+i,tl.where(good,value,-float('inf')),i<VC)


@tr.jit
def _account(DirectBad,Active,Good,Stats,ActualM,M:tl.constexpr,B:tl.constexpr,
             STRIDE:tl.constexpr,DrawRoute=None,Chosen=None,FINAL:tl.constexpr=0):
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
    if Chosen is not None:
        cap=tl.load(Chosen)
        small=(cap>0)&(cap<FINAL)
        full=cap==FINAL
        tl.atomic_add(Stats+offset+9,small.to(tl.int64),sem='relaxed')
        tl.atomic_add(Stats+offset+10,full.to(tl.int64),sem='relaxed')
        tl.atomic_add(Stats+offset+11,tl.sum((active&~direct&small).to(tl.int64),0),sem='relaxed')
        tl.atomic_add(Stats+offset+12,cap.to(tl.int64),sem='relaxed')
        tl.atomic_add(Stats+offset+13,((cap==0)&tl.load(Good)).to(tl.int64),sem='relaxed')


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
    early=state.get('early_tokens')
    if early is not None:
        if not getattr(path,'direct_token',False):raise ValueError('early token exit requires direct-token path')
        # Exclude successful early rows from the downstream direct plan.
        # The batch-level bad/force predicates still control final fallback.
        screen_bad=torch.where(early[0],1,screen_bad)
    rows={**state,'bad':screen_bad,'counts':expected}
    from .seed_policy import resolve_seed_mode
    directed=resolve_seed_mode(getattr(h,'performance_seed_mode','native'),m)=='directed'
    token_only=getattr(path,'direct_token',False)
    timing=getattr(path,'ordinary_timing',None)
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
    if timing:timing.mark('direct')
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
    if timing:timing.mark('union_start')
    if_body(needs_rescue,union)
    if timing:timing.mark('union')
    caps=getattr(path,'direct_rescue_caps',(c,)) if token_only else (c,)
    flags=torch.empty(len(caps),device=dev,dtype=torch.bool)
    chosen=torch.empty((),device=dev,dtype=torch.int32)
    rescue_ok=torch.empty((),device=dev,dtype=torch.bool)
    _plan_native[(1,)](uc,union_bad,needs_rescue,flags,chosen,rescue_ok,caps,num_warps=1)

    def native(cap,flag):
        # Never change the capture M. Native uses the same opaque stock
        # descriptor, verified for this smaller candidate-column capacity.
        v=h.native_linear(x,path.gather(ui[:cap],uc,cap,union_bad))
        _merge_native[(m,)](ui,uc,v,state['mask'],pending,expected,keys,values,union_bad,flag,
                            n,c,cap,tr.next_power_of_2(cap),num_warps=4)
    if timing:timing.mark('small_start')
    for i,cap in enumerate(caps[:-1]):
        flag=flags[i]
        if_body(flag,lambda cap=cap,flag=flag:native(cap,flag))
    if timing:timing.mark('small_native');timing.mark('native_start')
    if_body(flags[-1],lambda:native(c,flags[-1]))
    if timing:timing.mark('native')
    good=eligible&(~needs_rescue|(rescue_ok&(union_bad[0]==0)))
    if hasattr(path,'stats_buffer'):
        if token_only:
            # Final direct-use accounting waits for sampler rescue/fallback.
            path.direct_stats=(direct_bad,active,good,chosen)
        else:
            _account[(1,)](direct_bad,active,good,path.stats_buffer,path.stats_m,m,
                           tr.next_power_of_2(m),path.stats_width,num_warps=1)
    path.route.copy_(good.to(torch.int32))
    path.used_capacity[0].copy_(torch.where(good,c,0))
    path.packed_ids=ui
    path.rescue_capacity=chosen
    if token_only:
        # An invalid union forces the original Stock batch, including any
        # previously certified row. Never treat a stale certificate as live.
        path.sampler.direct_done=done&active&good
        path.sampler.direct_tokens=tokens
        path.packed_count=uc
    else:
        path.packed_count=torch.maximum(uc,emitted.max().reshape(1))
    if timing:
        direct_done=(direct_bad==0)&active&good
        timing.bind(union=needs_rescue,native=rescue_ok,pending=pending,
                    small_native=(chosen>0)&(chosen<c),full_native=flags[-1],
                    rescue_capacity=chosen,direct_done=direct_done)
    return path.packed_count


def account_token_routes(path):
    """Count only certified tokens actually returned, not later Stock draws."""
    direct_bad,active,good,chosen=path.direct_stats
    _account[(1,)](direct_bad,active,good,path.stats_buffer,path.stats_m,path.m,
                   tr.next_power_of_2(path.m),path.stats_width,path.sampler.route,chosen,path.capmax,num_warps=1)
