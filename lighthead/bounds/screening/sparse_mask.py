"""Build the exact final survivor mask from the terminal list.

For a valid row, the initial scan visits every vocabulary ID once and emits
each nonseed iff upper >= threshold. Each refinement intersects the old and
new intervals, so upper endpoints cannot increase. It visits its input list
once and emits exactly those that still satisfy that same threshold. Thus
the final mask is the union of the validated seed mask and terminal list.
The initial scan already wrote the seed mask to the final mask buffer.

Recheck terminal IDs, endpoints, membership and uniqueness here without
re-reading all discarded vocabulary entries. A per-row atomic bitset catches
a duplicate even across CTAs; counted unique entries still feed validate_meta.
Any invalid or overflowing list sets the existing fail-closed bad flag.
"""
import os
import torch
import triton as tr
import triton.language as tl
from lighthead.bounds.directed.kernels import finite


def sparse_mask_enabled(snapshots=False):
    # Keep the independent original full-vocabulary scan for diagnostic
    # snapshots/full audit and for direct A/B comparisons.
    return not snapshots and os.getenv('LIGHTHEAD_DEV_FULL_AUDIT')!='1' and os.getenv('LIGHTHEAD_SCREEN_MASK_SCAN','0')!='1'


@tr.jit
def scatter_terminal_mask(Ids,Terminal,L,U,SeedMask,Threshold,Mask,Seen,Counts,Bad,
                         N:tl.constexpr,WORDS:tl.constexpr,S:tl.constexpr,
                         B:tl.constexpr,CTA:tl.constexpr,ROW_BAD:tl.constexpr,
                         ActualM=None):
    row=tl.program_id(1)
    pid=tl.program_id(0)
    active=True if ActualM is None else row<tl.load(ActualM)
    if active:
        # Every distinct seed was already validated during seed_interval.
        raw=tl.load(Terminal+row)
        good_count=(raw>=0)&(raw<=N-S)
        if ~good_count:
            tl.atomic_or(Bad+(row if ROW_BAD else 0),1,sem='relaxed')
        count=tl.where(good_count,raw,0)
        th=tl.load(Threshold+row)
        lane=tl.arange(0,B)
        total=tl.full((),0,tl.int32)
        invalid=tl.full((),False,tl.int1)
        for start in range(pid*B,count,CTA*B):
            j=start+lane
            live=j<count
            key=tl.load(Ids+row*N+j,live,-1).to(tl.int64)
            valid=live&(key>=0)&(key<N)
            seed=tl.load(SeedMask+row*N+key,valid,True)
            lo=tl.load(L+row*N+key,valid,0.).to(tl.float32)
            hi=tl.load(U+row*N+key,valid,0.).to(tl.float32)
            good=valid&~seed&finite(lo)&finite(hi)&(lo<=hi)&(hi>=th)
            # Distinct bit per original token ID. Atomic OR returns the
            # previous word, detecting even a duplicate in another CTA.
            bit=(tl.full((B,),1,tl.uint32)<<(key.to(tl.uint32)&31)).to(tl.int32)
            old=tl.atomic_or(Seen+row*WORDS+key//32,bit,mask=good,sem='relaxed')
            unique=good&((old&bit)==0)
            invalid|=tl.sum((live&~unique).to(tl.int32),0)>0
            tl.store(Mask+row*N+key,True,unique)
            total+=tl.sum(unique.to(tl.int32),0)
        # Independent count of actual successful unique mask insertions.
        # The seed list's expected cardinality is checked by validate_meta.
        if pid==0:total+=S
        if total>0:tl.atomic_add(Counts+row,total,sem='relaxed')
        if invalid:tl.atomic_or(Bad+(row if ROW_BAD else 0),1,sem='relaxed')


def sparse_validate_mask(lo,hi,sm,t,mask,terminal_ids,terminal,bad,seed_count,
                         *,rowwise=False,actual_m=None):
    m,n=lo.shape
    words=tr.cdiv(n,32)
    seen=torch.zeros((m,words),device=lo.device,dtype=torch.int32)
    counts=torch.zeros_like(terminal)
    cta=4
    scatter_terminal_mask[(cta,m)](terminal_ids,terminal,lo,hi,sm,t,mask,
        seen,counts,bad,n,words,seed_count,128,cta,rowwise,actual_m,num_warps=4)
    return counts
