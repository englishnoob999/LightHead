"""Opt-in TP2 global lower cutoff and profile-only candidate counts."""
import torch
import torch.distributed as dist
import triton as tr
import triton.language as tl


def share_cutoff(t,bad,force,group):
    """Max of valid rank-local kth lower bounds, query by query.

    The global kth logit is no smaller than either rank-local kth logit.
    Keep all seeds; only nonseed candidates with upper < cutoff are pruned.
    Nonfinite or failed local bounds cannot contribute. Force/bypass still
    enters the exact same collective, with -inf as its contribution.
    The caller must use identical rows and K on both ranks.
    """
    if group is None:raise RuntimeError('global cutoff requires composite NCCL graph')
    good=(bad==0)&torch.isfinite(t)&~force
    peer=torch.where(good,t,-float('inf')).contiguous()
    dist.all_reduce(peer,op=dist.ReduceOp.MAX,group=group)
    t.copy_(torch.where(good,torch.maximum(t,peer),t))


@tr.jit
def _candidate_summary(A,B,C,D,Out,M:tl.constexpr,BLOCK:tl.constexpr,ActualM=None):
    r=tl.arange(0,BLOCK)
    real=M if ActualM is None else tl.load(ActualM)
    a=tl.load(A+r,r<real,0).to(tl.int64);b=tl.load(B+r,r<real,0).to(tl.int64)
    c=tl.load(C+r,r<real,0).to(tl.int64);d=tl.load(D+r,r<real,0).to(tl.int64)
    tl.store(Out,tl.sum(a,0));tl.store(Out+1,tl.max(a,0))
    tl.store(Out+2,tl.sum(b,0));tl.store(Out+3,tl.max(b,0))
    tl.store(Out+4,tl.sum(c,0));tl.store(Out+5,tl.max(c,0))
    tl.store(Out+6,tl.sum(d,0));tl.store(Out+7,tl.max(d,0))


def candidate_summary(state,actual_m=None):
    counts=[state['initial'],*state['stage_counts']]
    if len(counts)!=4:raise RuntimeError('expected initial plus three stages')
    m=counts[0].numel()
    out=torch.empty(8,device=counts[0].device,dtype=torch.int64)
    _candidate_summary[(1,)](*counts,out,m,tr.next_power_of_2(m),ActualM=actual_m,num_warps=1)
    return out
