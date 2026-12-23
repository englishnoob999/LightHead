"""Bounded, certified small-query dense rescue for mapped greedy draft.

A Q-row F.linear is not assumed bitwise equal to the original M-row GEMM.
Under the existing FP16-input / FP32-accumulation error contract, the
observed half logit encloses the true dot after adding the inverse rounding
cell and *both* GEMM error allowances. A winner is committed only if that
lower endpoint defeats every rival's upper endpoint in mapped token order.
All unresolved rows retain the original exact-shape stock fallback.
"""
import torch
import torch.nn.functional as F
import triton as tr
import triton.language as tl
from lighthead.bounds.directed.kernels import au, ad, mu, finite, inverse_cell


def rescue_q(m):
    # One Q=4 graph, for high-M shapes only. Small shapes keep the old route.
    return 4 if m>=16 else 0


@tr.jit
def _plan(Done, Force, Ids, Count, Small, Stats,
          M:tl.constexpr,Q:tl.constexpr,B:tl.constexpr):
    r=tl.arange(0,B)
    fail=(r<M)&~tl.load(Done+r,r<M,True)
    count=tl.sum(fail.to(tl.int32),0)
    small=(count>0)&(count<=Q)&~tl.load(Force)
    ordered=tl.sort(tl.where(fail,r,M))
    tl.store(Ids+r,tl.where(small&(ordered<M),ordered,0).to(tl.int64),r<Q)
    tl.store(Count,count);tl.store(Small,small)
    if small:
        tl.atomic_add(Stats,1,sem='relaxed')
        tl.atomic_add(Stats+1,count.to(tl.int64),sem='relaxed')
    elif count>0:
        tl.atomic_add(Stats+3,1,sem='relaxed')


@tr.jit
def _interval(c, hn, wn, ACC:tl.constexpr):
    err=mu(mu(hn,wn),ACC)
    rad=au(au(err,err),inverse_cell(c,tl.float16))
    l=ad(c,-rad).to(tl.float16,fp_downcast_rounding="rtne").to(tl.float32)
    u=au(c,rad).to(tl.float16,fp_downcast_rounding="rtne").to(tl.float32)
    good=finite(c)&finite(l)&finite(u)&finite(hn)&finite(wn)&(hn>=0.)&(wn>=0.)&(l<=u)
    return l,u,good


@tr.jit
def _verify(Logits, Winner, Ids, Count, Small, WN, HN, Targets, Bad,
            N:tl.constexpr,B:tl.constexpr,ACC:tl.constexpr):
    i=tl.program_id(1)
    if tl.load(Small)&(i<tl.load(Count)):
        row=tl.load(Ids+i)
        winner=tl.load(Winner+i).to(tl.int32)
        valid=(winner>=0)&(winner<N)
        hn=tl.load(HN+row)
        c=tl.load(Logits+i*N+winner,valid,0.).to(tl.float32)
        wn=tl.load(WN+winner,valid,0.)
        lo,_,wg=_interval(c,hn,wn,ACC)
        target=tl.load(Targets+winner,valid,2147483647)
        j=tl.program_id(0)*B+tl.arange(0,B)
        active=j<N
        v=tl.load(Logits+i*N+j,active,0.).to(tl.float32)
        w=tl.load(WN+j,active,0.)
        _,hi,good=_interval(v,hn,w,ACC)
        mapped=tl.load(Targets+j,active,2147483647)
        loses=(j!=winner)&((hi>lo)|((hi==lo)&(mapped<target)))
        invalid=active&(~good|(mapped<0)|(mapped>=2147483647)|loses)
        if ~valid|~wg|(target<0)|(target>=2147483647)|(tl.sum(invalid.to(tl.int32),0)>0):
            tl.atomic_or(Bad+i,1,sem='relaxed')


@tr.jit
def _commit(Winner,Ids,Count,Small,Targets,Bad,Tokens,Done,Stats,
            Q:tl.constexpr,B:tl.constexpr):
    i=tl.arange(0,B)
    active=(i<Q)&tl.load(Small)&(i<tl.load(Count))
    good=active&(tl.load(Bad+i,active,1)==0)
    key=tl.load(Winner+i,good,0)
    target=tl.load(Targets+key,good,0)
    row=tl.load(Ids+i,good,0)
    tl.store(Tokens+row,target,good)
    tl.store(Done+row,True,good)
    tl.atomic_add(Stats+2,tl.sum(good.to(tl.int32),0).to(tl.int64),sem='relaxed')


@tr.jit
def _remaining(Done,Fallback,Small,Stats,M:tl.constexpr,B:tl.constexpr):
    if tl.load(Small):
        r=tl.arange(0,B)
        remain=tl.sum(((r<M)&~tl.load(Done+r,r<M,True)).to(tl.int32),0)
        tl.store(Fallback,remain>0)
        if remain>0:tl.atomic_add(Stats+3,1,sem='relaxed')


def finish_small_draft(path,if_body,state,done,fallback):
    """Flat conditional graph: attempt Q rows, then update full-M predicate."""
    q=path.draft_rescue_q;m=path.m;n=path.n
    dev=path.x.device
    ids=torch.empty(q,device=dev,dtype=torch.long)
    count=torch.empty((),device=dev,dtype=torch.int32)
    small=torch.empty((),device=dev,dtype=torch.bool)
    bad=torch.empty(q,device=dev,dtype=torch.int32)
    stats=path.draft_rescue_stats
    _plan[(1,)](done,path.force,ids,count,small,stats,
                m,q,tr.next_power_of_2(m),num_warps=1)

    def rescue():
        # No expanded target-vocabulary logits: only the actual draft head.
        logits=F.linear(path.x.index_select(0,ids),path.head.w)
        winner=logits.argmax(dim=1)
        bad.zero_()
        _verify[(tr.cdiv(n,256),q)](logits,winner,ids,count,small,
            path.head.wn,state['hn'],path.draft_targets,bad,n,256,path.head.acc,
            num_warps=4,enable_fp_fusion=False)
        _commit[(1,)](winner,ids,count,small,path.draft_targets,bad,
            path.draft_tokens,done,stats,q,tr.next_power_of_2(q),num_warps=1)
        _remaining[(1,)](done,fallback,small,stats,m,tr.next_power_of_2(m),num_warps=1)

    if_body(small,rescue)
