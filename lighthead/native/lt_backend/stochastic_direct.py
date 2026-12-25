"""Certified row-local raw FP16 packets for finite-support stochastic sampling.

Unlike greedy argmax, probabilities require each retained raw logit's actual
stock FP16 value. Potential top-k members must collapse to one *bit pattern*.
An uncertain candidate may be omitted only if its upper bound is strictly
below the kth exact value. Retain all exact cutoff ties; any uncertainty at
or above the cutoff takes Native rescue or stock. The supported temperature
interval preserves the ordering of distinct binary16 values in binary32.
"""
import torch
import triton as tr
import triton.language as tl

from .greedy_direct import _bound_candidates
from lighthead.bounds.directed.kernels import finite


@tr.jit
def _plan(Count, Counts, RowBad, Force, Enabled, Flag,
          M:tl.constexpr, S:tl.constexpr, C:tl.constexpr, B:tl.constexpr):
    row=tl.arange(0,B)
    terminal=tl.load(Count+row,row<M,-1)
    count=terminal+S
    ok=(row<M)&(terminal>=0)&(count>0)&(count<=C)
    ok &= (count==tl.load(Counts+row,row<M,-1))&(tl.load(RowBad+row,row<M,1)==0)
    tl.store(Flag,(tl.sum(ok.to(tl.int32),0)>0)&~tl.load(Force)&tl.load(Enabled))


@tr.jit
def _finalize(TempKeys,Lower,Upper,Count,Counts,ScreenBad,Force,Enabled,
              Keys,Raw,RowBad,K,Emitted,N:tl.constexpr,S:tl.constexpr,C:tl.constexpr,
              B:tl.constexpr,TOPK:tl.constexpr,Diag=None,PrunedKeys=None,PrunedCount=None,Mask=None):
    row=tl.program_id(0)
    slot=tl.arange(0,B)
    terminal=tl.load(Count+row)
    count=terminal+S
    candidate=((terminal>=0)&(count>0)&(count<=C)&(count==tl.load(Counts+row))
               &(tl.load(ScreenBad+row)==0)&~tl.load(Force)&tl.load(Enabled))
    valid=tl.full((),False,tl.int1)
    emitted=tl.full((),0,tl.int32)
    if Diag is not None:
        # Reset every replay; never expose uncaptured/stale intervals.
        tl.store(Diag+row*2,0)
        tl.store(Diag+row*2+1,0)
    if PrunedCount is not None:tl.store(PrunedCount+row,-1)
    if candidate:
        active=slot<count
        key=tl.load(TempKeys+row*C+slot,active,N)
        lo=tl.load(Lower+row*C+slot,active,-float('inf'))
        hi=tl.load(Upper+row*C+slot,active,float('inf'))
        lbits=lo.to(tl.float16).to(tl.int16,bitcast=True)
        ubits=hi.to(tl.float16).to(tl.int16,bitcast=True)
        # Validate the entire pre-rescore candidate list even if some members
        # will later be discarded. Completeness/uniqueness cannot be inferred
        # from the smaller emitted packet.
        member=active&(key>=0)&(key<N)&finite(lo)&finite(hi)&(lo<=hi)
        exact=member&(lo==hi)&(lbits==ubits)&(lo!=0.)
        exact &= lo == lo.to(tl.float16).to(tl.float32)
        sorted_keys=tl.sort(tl.where(member,key,N))
        prev=tl.gather(sorted_keys,tl.maximum(slot-1,0),axis=0)
        duplicate=(slot>0)&(sorted_keys<N)&(sorted_keys==prev)
        complete=((tl.sum(member.to(tl.int32),0)==count)
                  &(tl.sum(duplicate.to(tl.int32),0)==0))
        if Diag is not None:
            tl.store(Diag+row*2,complete.to(tl.int32))
            tl.store(Diag+row*2+1,count)
        if TOPK:
            k=tl.load(K+row)
            ranked=tl.sort(tl.where(exact,lo,-float('inf')),descending=True)
            cutoff=tl.max(tl.where(slot==k-1,ranked,-float('inf')),0)
            enough=(k>0)&(k<=C)&(tl.sum(exact.to(tl.int32),0)>=k)&finite(cutoff)
            # Strict comparison retains every cutoff tie. This also proves
            # the real kth value equals cutoff: k exact values meet it and
            # every omitted candidate is strictly lower.
            possible=member&(hi>=cutoff)
            valid=complete&enough&(tl.sum((possible&~exact).to(tl.int32),0)==0)
            keep=possible&exact
            if PrunedCount is not None:
                # Only rows that cannot use the exact packet need this
                # refinement. L is the kth largest *certified lower*
                # endpoint; >= retains all possible top-k and ties.
                if complete&~valid&(k>0)&(k<=count):
                    ranked_lower=tl.sort(tl.where(member,lo,-float('inf')),descending=True)
                    kth_lower=tl.max(tl.where(slot==k-1,ranked_lower,-float('inf')),0)
                    retained=member&(hi>=kth_lower)
                    kept=tl.sum(retained.to(tl.int32),0)
                    if finite(kth_lower)&(kept>=k)&(kept<count):
                        # Complete/unique list was verified above. Do not
                        # mutate seed and terminal buffers; downstream sparse
                        # union consumes this explicit list instead.
                        remove=member&~retained
                        tl.store(Mask+row*N+key,False,remove)
                        dst=tl.cumsum(retained.to(tl.int32),0)-1
                        tl.store(PrunedKeys+row*C+dst,key,retained)
                        tl.store(PrunedCount+row,kept)
                        tl.store(Counts+row,kept)
        else:
            valid=complete&(tl.sum(exact.to(tl.int32),0)==count)
            keep=active&exact
        emitted=tl.where(valid,tl.sum(keep.to(tl.int32),0),0)
        # Compact via sorted slot indices rather than overlapping writes.
        # Original candidate order is preserved; tail is N/-inf.
        order=tl.sort(tl.where(keep,slot,B+slot))
        source=tl.minimum(order,B-1)
        out_key=tl.gather(key,source,axis=0)
        out_lo=tl.gather(lo,source,axis=0)
        output=valid&(slot<emitted)
        tl.store(Keys+row*C+slot,tl.where(output,out_key,N),slot<C)
        tl.store(Raw+row*C+slot,tl.where(output,out_lo,-float('inf')).to(tl.float16),slot<C)
    else:
        tl.store(Keys+row*C+slot,N,slot<C)
        tl.store(Raw+row*C+slot,-float('inf'),slot<C)
    tl.store(RowBad+row,(~valid).to(tl.int32))
    if TOPK:tl.store(Emitted+row,emitted)


def direct_pack(path,state,if_body,keys,raw,row_bad,cap,*,emitted_count=None,top_k=None,reuse_seed_bounds=False):
    """Fill a bounded [M,cap] complete raw packet for each certified row.

    Requires rowwise screening, qualified FP16, and its validated mask and
    survivor counts. `row_bad[i]==0` denotes a valid packet; failed rows get
    only N/-inf sentinels. The caller owns subsequent Native rescue/fallback.
    With emitted_count (int32 [M]), use top_k or path.spec_k and retain exact potential
    top-k members, including all ties; trailing slots are sentinels and
    emitted_count reports their compact prefix length (0 for a rejected row).
    The caller must compare the emitted cardinality, rather than the original
    screening cardinality, only for rows accepted by this certificate.
    Without emitted_count, retain the original all-survivor exact contract.
    """
    x,head=path.x,path.head
    m,n,d=path.m,path.n,path.d
    s=path.seed_count
    if not (x.dtype==torch.float16 and raw.dtype==torch.float16
            and keys.dtype==torch.int32 and row_bad.dtype==torch.int32
            and keys.shape==raw.shape==(m,cap) and row_bad.shape==(m,)
            and s<=cap<=512 and path.policy in ('qualified','interval')
            and state['bad'].shape==(m,) and state['counts'].shape==(m,)):
        raise ValueError('invalid stochastic directed packet contract')
    if not all(t.is_contiguous() and t.device==x.device for t in (keys,raw,row_bad)):
        raise ValueError('invalid packet storage')
    topk=emitted_count is not None
    k=path.spec_k if topk and top_k is None else top_k
    if topk:
        if (emitted_count.dtype!=torch.int32 or emitted_count.shape!=(m,)
            or emitted_count.device!=x.device or not emitted_count.is_contiguous()
            or k.dtype!=torch.int32 or k.shape!=(m,)
            or k.device!=x.device or not k.is_contiguous()):
            raise ValueError('invalid top-k packet count contract')
    dev=x.device
    temp=torch.empty_like(keys)
    lower=torch.empty_like(raw,dtype=torch.float32)
    upper=torch.empty_like(lower)
    done=torch.zeros(m,device=dev,dtype=torch.bool)
    enabled=path.enabled[-1:]
    flag=torch.empty((),device=dev,dtype=torch.bool)
    _plan[(1,)](state['terminal'],state['counts'],state['bad'],path.force,enabled,
        flag,m,s,cap,tr.next_power_of_2(m),num_warps=1)
    bd=tr.next_power_of_2(d)
    tile=min(4,max(1,8192//bd))
    cta=min(32,tr.cdiv(cap,tile))

    def direct():
        _bound_candidates[(cta,m)](
            x,head.w,state['hn'],head.wn,state['seed'],state['seed_lower'],
            state['seed_upper'],state['terminal_ids'],state['terminal'],
            state['counts'],state['mask'],state['lower'],state['upper'],
            state['bad'],done,path.force,enabled,temp,temp,lower,upper,
            n,d,s,cap,head.acc,bd,tile,cta,False,REUSE_SEED=reuse_seed_bounds,
            num_warps=4,enable_fp_fusion=False)
    if_body(flag,direct)
    timer=getattr(path,'spec_timing',None)
    diagnostic=bool(topk and timer is not None and getattr(timer,'uncertain_candidates',False))
    diag=torch.empty((m,2),device=dev,dtype=torch.int32) if diagnostic else None
    if diagnostic:
        # The captured graph owns these compact arrays. Keep references
        # until the untimed host-side report reads them after replay.
        path.spec_interval_diagnostic=(temp,lower,upper,diag)
    prune=bool(topk and getattr(path,'spec_prune_native_union',False))
    pruned_keys=torch.empty_like(keys) if prune else None
    pruned_count=torch.empty_like(row_bad) if prune else None
    if prune:
        state['pruned_union_keys']=pruned_keys
        state['pruned_union_count']=pruned_count
    _finalize[(m,)](temp,lower,upper,state['terminal'],state['counts'],
        state['bad'],path.force,enabled,keys,raw,row_bad,
        k if topk else row_bad,emitted_count if topk else row_bad,
        n,s,cap,tr.next_power_of_2(cap),topk,Diag=diag,PrunedKeys=pruned_keys,
        PrunedCount=pruned_count,Mask=state['mask'] if prune else None,num_warps=4)
    return row_bad
