"""TP2 shared query lower cutoff and profile-only candidate counts."""
import torch
import torch.distributed as dist
import triton as tr
import triton.language as tl


@tr.jit
def effective_screen_rows(Force,Out,M:tl.constexpr,ActualM=None):
    # A disabled local rank must not screen stale X, yet must still enter
    # every NCCL node with the original wire geometry. Never change ActualM.
    real=M if ActualM is None else tl.load(ActualM)
    tl.store(Out,tl.where(tl.load(Force),0,real))


def share_cutoff(t,bad,force,group,actual_m=None,*,diagnostic_local=False):
    """Max of valid rank-local kth lower bounds, query by query.

    The global kth logit is no smaller than either rank-local kth logit.
    Keep all seeds; only nonseed candidates with upper < cutoff are pruned.
    Nonfinite or failed local bounds cannot contribute. Force/bypass still
    enters the exact same collective, with -inf as its contribution.
    Each real row can have its own K. The sync wire verifies that its
    metadata agrees on both ranks before any sampled result is accepted.
    A skipped padded row must not contribute or consume a cutoff.
    """
    if group is None:raise RuntimeError('global cutoff requires composite NCCL graph')
    good=(bad==0)&torch.isfinite(t)&~force
    if actual_m is not None:good &= torch.arange(t.numel(),device=t.device)<actual_m
    peer=torch.where(good,t,-float('inf')).contiguous()
    if not diagnostic_local:dist.all_reduce(peer,op=dist.ReduceOp.MAX,group=group)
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
