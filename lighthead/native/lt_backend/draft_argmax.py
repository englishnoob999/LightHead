"""Token-only greedy fast path: certify a winner from directed intervals.

The candidate screen retains every potential argmax, including ties. For each
row, combine native/rowwise seed intervals and terminal intervals in one CTA.
If a lower endpoint wins against every rival upper endpoint (using *mapped*
target token IDs for ties), no FP16 final GEMM or logits matrix is necessary.
Ambiguous or malformed rows remain unresolved for the direct/native fallback.
"""
import triton as tr
import triton.language as tl


@tr.jit
def _certify_draft(Seed, SL, SU, Terminal, Count, Counts, Lower, Upper, Mask, Bad,
                   Targets, Force, Enabled, Tokens, Done,
                   N:tl.constexpr, S:tl.constexpr, CAP:tl.constexpr,
                   B:tl.constexpr, MAPPED:tl.constexpr, ActualM=None):
    row=tl.program_id(0)
    live=True if ActualM is None else row<tl.load(ActualM)
    count=tl.load(Count+row)
    if live & (tl.load(Bad+row)==0) & ~tl.load(Force) & tl.load(Enabled) & (count>=0) & (count+S<=CAP) & (count+S==tl.load(Counts+row)):
        j=tl.arange(0,B)
        seed=j<S
        term=(j>=S)&(j<S+count)
        active=seed|term
        sid=tl.load(Seed+row*S+j,seed,N).to(tl.int64)
        tid=tl.load(Terminal+row*N+j-S,term,N).to(tl.int64)
        key=tl.where(seed,sid,tid)
        valid=active&(key>=0)&(key<N)
        retained=tl.load(Mask+row*N+key,valid,False)
        lo=tl.where(seed,tl.load(SL+row*S+j,seed,0.),tl.load(Lower+row*N+key,term&valid,0.).to(tl.float32))
        hi=tl.where(seed,tl.load(SU+row*S+j,seed,0.),tl.load(Upper+row*N+key,term&valid,0.).to(tl.float32))
        if MAPPED:
            mapped=tl.load(Targets+key,valid,2147483647)
        else:
            mapped=key.to(tl.int32)
        good=valid&retained&(tl.abs(lo)<float('inf'))&(tl.abs(hi)<float('inf'))&(lo<=hi)&(mapped>=0)&(mapped<2147483647)
        # Each candidate's mapped ID is unique, as checked at startup. Also
        # reject a malformed repeated list ID, rather than certifying a packet
        # which could have omitted another possible maximum.
        ordered=tl.sort(tl.where(valid,key,N).to(tl.int32))
        prev=tl.gather(ordered,tl.maximum(j-1,0),axis=0)
        dup=(j>0)&(ordered<N)&(ordered==prev)
        best_lower=tl.max(tl.where(good,lo,-float('inf')),axis=0)
        winner=tl.min(tl.where(good&(lo==best_lower),mapped,2147483647),axis=0)
        # A rival may tie only if its target-vocabulary ID sorts *after* us.
        uncertain=good&(mapped!=winner)&((hi>best_lower)|((hi==best_lower)&(mapped<winner)))
        if (winner<2147483647)&(tl.sum((active&~good).to(tl.int32),axis=0)==0)&(tl.sum(dup.to(tl.int32),axis=0)==0)&(tl.sum(uncertain.to(tl.int32),axis=0)==0):
            if MAPPED:
                tl.store(Tokens+row,winner)
            else:
                tl.store(Tokens+row*3,winner)
                tl.store(Tokens+row*3+1,winner)
                tl.store(Tokens+row*3+2,winner)
            tl.store(Done+row,True)


def certify_greedy_intervals(path,state,done):
    """Claim only provably correct token rows, leaving ambiguity untouched."""
    mapped=path.draft_targets is not None
    if not mapped and not path.greedy_target:
        raise ValueError('interval shortcut requires token-only output')
    # Avoid a huge reduction for outlier lists; direct/native can handle them.
    cap=min(path.capmax,max(128,path.seed_count))
    _certify_draft[(path.m,)](
        state['seed'],state['seed_lower'],state['seed_upper'],
        state['terminal_ids'],state['terminal'],state['counts'],state['lower'],state['upper'],
        state['mask'],state['bad'],path.draft_targets if mapped else state['seed'],
        path.force,path.enabled[-1:],path.draft_tokens if mapped else path.target_tokens,
        done,path.n,path.seed_count,cap,tr.next_power_of_2(cap),mapped,
        getattr(path,'active_m',None),num_warps=4,
    )


def certify_draft_intervals(path,state,done):
    if path.draft_targets is None:
        raise ValueError('interval shortcut requires an EAGLE vocabulary mapping')
    return certify_greedy_intervals(path,state,done)
