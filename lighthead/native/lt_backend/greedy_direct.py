"""Row-local, interval-certified greedy rescore for speculative TP1.

The direct projection does not assume equality of FP32 reduction order with
the native head. It rounds outward pre-round dot bounds to the stock logit
dtype, then certifies the argmax (including the mapped draft tie order).
Only unresolved rows can trigger a Native-qualified compact rescue; a failed
rescue leaves the original exact-shape dense fallback responsible for its
token. Well-separated winners never enter a candidate union or compact GEMM.
"""
import torch
import torch.nn.functional as F
import triton as tr
import triton.language as tl

from lighthead.bounds.directed.kernels import ad, au, mu, finite, native_rows
from lighthead.bounds.screening.kernels import union_compact
from lighthead.bounds.screening.sparse_union import compact as sparse_union,select_spec
from lighthead.integration.vllm.greedy_target import stock_target_tokens

# A per-row cap bounds latency and temporary memory, rather than scaling the
# vocabulary union with M. Overflow never truncates a certified candidate.
MAX_DIRECT_CANDIDATES = 512


@tr.jit
def _pending_rows(Done, RowBad, Count, Force, Enabled, Pending, BeforeDirect, RouteCounts,
                  M: tl.constexpr, B: tl.constexpr, S: tl.constexpr,
                  CAP: tl.constexpr):
    row = tl.arange(0, B)
    live = row < M
    count = tl.load(Count+row, live, 0)
    eligible = live & ~tl.load(Done+row, live, True)
    eligible &= (tl.load(RowBad+row, live, 1) == 0) & (count >= 0) & (count+S <= CAP)
    tl.store(Pending, (tl.sum(eligible.to(tl.int32), 0) > 0)
             & ~tl.load(Force) & tl.load(Enabled))
    done = tl.sum(tl.load(Done+row, live, False).to(tl.int32), 0)
    tl.store(BeforeDirect, done)
    tl.atomic_add(RouteCounts+3, done.to(tl.int64), sem='relaxed')


@tr.jit
def _bound_candidates(H, W, HN, WN, Seed, SeedLo, SeedHi,
                      Terminal, Count, Counts, Mask, OldLo, OldHi,
                      RowBad, Done, Force, Enabled, Targets,
                      Keys, Lower, Upper,
                      N: tl.constexpr, D: tl.constexpr, S: tl.constexpr,
                      CAP: tl.constexpr, ACC: tl.constexpr,
                      BD: tl.constexpr, TILE: tl.constexpr, CTA: tl.constexpr,
                      MAPPED: tl.constexpr, REUSE_SEED:tl.constexpr=False):
    row = tl.program_id(1)
    pid = tl.program_id(0)
    terminal = tl.load(Count+row)
    count = terminal + S
    if ((terminal >= 0) & (count <= CAP) & (count == tl.load(Counts+row))
            & (tl.load(RowBad+row) == 0) & ~tl.load(Done+row)
            & ~tl.load(Force) & tl.load(Enabled)):
        d = tl.arange(0, BD)
        h = tl.load(H+row*D+d, d<D, 0).to(tl.float32)
        hn = tl.load(HN+row)
        for start in range(pid*TILE, count, CTA*TILE):
            slot = start + tl.arange(0, TILE)
            active = slot < count
            seed_slot = slot < S
            sid = tl.load(Seed+row*S+slot, active&seed_slot, -1).to(tl.int64)
            tid = tl.load(Terminal+row*N+slot-S, active&~seed_slot, -1).to(tl.int64)
            key = tl.where(seed_slot, sid, tid)
            valid = active & (key >= 0) & (key < N)
            keep = valid & tl.load(Mask+row*N+key, valid, False)
            needed=keep&~seed_slot if REUSE_SEED else keep
            w = tl.load(W+key[:,None]*D+d[None,:],
                        needed[:,None]&(d[None,:]<D), 0).to(tl.float32)
            # Products of two finite FP16 operands are exactly representable
            # in FP32. Share the product and direct only the two reductions.
            prod=h[None,:]*w
            dl = tl.reduce(prod, 1, ad)
            du = tl.reduce(prod, 1, au)
            e = mu(mu(hn, tl.load(WN+key, keep, 0)), ACC)
            lo = ad(dl, -e).to(H.dtype.element_ty, fp_downcast_rounding='rtne').to(tl.float32)
            hi = au(du, e).to(H.dtype.element_ty, fp_downcast_rounding='rtne').to(tl.float32)

            # The screening already supplied independent outward intervals.
            # Their intersection is still conservative; a contradiction fails
            # closed instead of choosing one of the inconsistent bounds.
            old_l = tl.where(seed_slot, tl.load(SeedLo+row*S+slot, active&seed_slot, 0.),
                             tl.load(OldLo+row*N+key, keep&~seed_slot, 0.).to(tl.float32))
            old_u = tl.where(seed_slot, tl.load(SeedHi+row*S+slot, active&seed_slot, 0.),
                             tl.load(OldHi+row*N+key, keep&~seed_slot, 0.).to(tl.float32))
            if REUSE_SEED:
                # The directed seed interval is already a stock-rounded
                # conservative bound from the same dot. Avoid rereading W.
                lo=tl.where(seed_slot,old_l,lo)
                hi=tl.where(seed_slot,old_u,hi)
            good = keep & finite(lo) & finite(hi) & finite(old_l) & finite(old_u)
            lo = tl.maximum(lo, old_l)
            hi = tl.minimum(hi, old_u)
            good &= lo <= hi
            if MAPPED:
                token = tl.load(Targets+key, good, 2147483647)
                good &= (token >= 0) & (token < 2147483647)
            else:
                token = key.to(tl.int32)
            tl.store(Keys+row*CAP+slot, tl.where(good, token, 2147483647), active)
            tl.store(Lower+row*CAP+slot, tl.where(good, lo, -float('inf')), active)
            tl.store(Upper+row*CAP+slot, tl.where(good, hi, float('inf')), active)


@tr.jit
def _choose_winners(Keys, Lower, Upper, Count, Counts, RowBad, Done,
                    Force, Enabled, Tokens,
                    S: tl.constexpr, CAP: tl.constexpr, B: tl.constexpr,
                    MAPPED: tl.constexpr):
    row = tl.program_id(0)
    terminal = tl.load(Count+row)
    count = terminal+S
    if ((terminal >= 0) & (count <= CAP) & (count == tl.load(Counts+row))
            & (tl.load(RowBad+row) == 0) & ~tl.load(Done+row)
            & ~tl.load(Force) & tl.load(Enabled)):
        slot = tl.arange(0, B)
        active = slot < count
        key = tl.load(Keys+row*CAP+slot, active, 2147483647)
        lo = tl.load(Lower+row*CAP+slot, active, -float('inf'))
        hi = tl.load(Upper+row*CAP+slot, active, float('inf'))
        valid = active & (key >= 0) & (key < 2147483647) & finite(lo) & finite(hi) & (lo<=hi)
        # Refuse missing/duplicate list members. The validated mask cardinality
        # plus unique, valid members proves the entire survivor set is present.
        keys = tl.sort(tl.where(valid, key, 2147483647))
        prev = tl.gather(keys, tl.maximum(slot-1, 0), axis=0)
        duplicate = (slot > 0) & (keys < 2147483647) & (keys == prev)
        lower = tl.max(tl.where(valid, lo, -float('inf')), 0)
        winner = tl.min(tl.where(valid&(lo==lower), key, 2147483647), 0)
        other = valid & (key != winner)
        loses = other & ((hi>lower)|((hi==lower)&(key<winner)))
        safe = ((tl.sum((active&~valid).to(tl.int32),0)==0)
                & (tl.sum(duplicate.to(tl.int32),0)==0)
                & (winner<2147483647) & (tl.sum(loses.to(tl.int32),0)==0))
        if safe:
            if MAPPED:
                tl.store(Tokens+row, winner)
            else:
                # All three vLLM consumers share the same finite winner.
                tl.store(Tokens+row*3, winner)
                tl.store(Tokens+row*3+1, winner)
                tl.store(Tokens+row*3+2, winner)
            tl.store(Done+row, True)



@tr.jit
def _prepare_rescue(Done, RowBad, Counts, Force, Enabled, Groups, Flag,
                    BeforeDirect, BeforeRescue, RouteCounts,
                    M: tl.constexpr, B: tl.constexpr, CAP: tl.constexpr):
    row = tl.arange(0,B)
    live = row<M
    done = tl.load(Done+row,live,False)
    count = tl.load(Counts+row,live,0)
    good = (live & ~done & (tl.load(RowBad+row,live,1)==0)
            & (count>0) & (count<=CAP) & ~tl.load(Force) & tl.load(Enabled))
    tl.store(Groups+row,tl.where(good,0,-1),live)
    tl.store(Flag,tl.sum(good.to(tl.int32),0)>0)
    total = tl.sum(done.to(tl.int32),0)
    tl.store(BeforeRescue,total)
    tl.atomic_add(RouteCounts+4,(total-tl.load(BeforeDirect)).to(tl.int64),sem='relaxed')


@tr.jit
def _plan_rescue(Count,Bad,Flag,N:tl.constexpr,CAP:tl.constexpr):
    count=tl.load(Count)
    tl.store(Flag,(count>0)&(count<=CAP)&(count<=N)&(tl.load(Bad)==0))


@tr.jit
def _native_winners(Ids,Count,Values,Mask,Counts,RowBad,UnionBad,Groups,
                    Targets,Done,Tokens,
                    N:tl.constexpr,CAP:tl.constexpr,B:tl.constexpr,MAPPED:tl.constexpr):
    row=tl.program_id(0)
    count=tl.load(Count)
    if ((tl.load(Groups+row)==0)&~tl.load(Done+row)&(tl.load(RowBad+row)==0)
            &(tl.load(UnionBad)==0)&(count>0)&(count<=CAP)):
        col=tl.arange(0,B)
        active=col<count
        key=tl.load(Ids+col,active,-1)
        valid=active&(key>=0)&(key<N)
        keep=valid&tl.load(Mask+row*N+key,valid,False)
        value=tl.load(Values+row*CAP+col,keep,-float('inf')).to(tl.float32)
        if MAPPED:
            token=tl.load(Targets+key,keep,2147483647)
        else:
            token=key
        # The unresolved-only union is generated from the validated mask.
        # Each row must retain its expected full mask cardinality.
        bad=(active&~valid)|(keep&(~finite(value)|(token<0)|(token>=2147483647)))
        best=tl.max(value,0)
        winner=tl.min(tl.where(keep&(value==best),token,2147483647),0)
        if ((winner<2147483647)&(tl.sum(bad.to(tl.int32),0)==0)
                &(tl.sum(keep.to(tl.int32),0)==tl.load(Counts+row))):
            if MAPPED:
                tl.store(Tokens+row,winner)
            else:
                tl.store(Tokens+row*3,winner)
                tl.store(Tokens+row*3+1,winner)
                tl.store(Tokens+row*3+2,winner)
            tl.store(Done+row,True)


@tr.jit
def _finish_direct(Done, Route, Fallback, BeforeRescue, RouteCounts,
                   M:tl.constexpr,B:tl.constexpr):
    row=tl.arange(0,B)
    done=tl.load(Done+row,row<M,False)
    count=tl.sum(done.to(tl.int32),0)
    tl.store(Route,tl.where(count==M,1,tl.where(count>0,2,0)))
    tl.store(Fallback,count<M)
    tl.atomic_add(RouteCounts+5,(count-tl.load(BeforeRescue)).to(tl.int64),sem='relaxed')
    tl.atomic_add(RouteCounts+6,(M-count).to(tl.int64),sem='relaxed')


def _native_rescue(path,if_body,state,done,tokens,mapped,enabled,before_direct):
    """Compact only unresolved valid rows. Keep conditional nodes flat."""
    x,head=path.x,path.head
    m,n,cap=path.m,path.n,path.capmax
    dev=x.device
    groups=torch.empty(m,device=dev,dtype=torch.int32)
    flag=torch.empty((),device=dev,dtype=torch.bool)
    before_rescue=torch.empty((),device=dev,dtype=torch.int32)
    row_tile=tr.next_power_of_2(m)
    _prepare_rescue[(1,)](
        done,state['bad'],state['counts'],path.force,enabled,groups,flag,
        before_direct,before_rescue,path.route_counts,m,row_tile,cap,num_warps=1,
    )
    ids=torch.empty(cap,device=dev,dtype=torch.int32)
    count=torch.zeros(1,device=dev,dtype=torch.int32)
    union_bad=torch.zeros_like(count)
    vocab_tile=min(64,4096//row_tile) if m>16 else 256
    use_sparse=select_spec(path,state)

    def compact():
        if use_sparse:
            sparse_union(state,ids,count,union_bad,n,m,cap,rows=groups,group=0)
        else:
            union_compact[(tr.cdiv(n,vocab_tile),)](
                state['mask'],ids,count,union_bad,n,m,row_tile,cap,vocab_tile,
                groups,0,num_warps=4,
            )

    if_body(flag,compact)
    # Planning runs on the parent graph, not nested inside compact or rescore.
    _plan_rescue[(1,)](count,union_bad,flag,n,cap,num_warps=1)

    def rescore():
        values=head.native_linear(x,path.gather(ids,count,cap,union_bad))
        if path.policy=='interval':
            bad=state['bad']
            native_rows[(cap,m)](
                x,head.w,head.wn,state['hn'],ids,count,state['mask'],values,
                bad,bad,bad,n,path.d,cap,head.acc,tr.next_power_of_2(path.d),
                False,True,True,groups,0,num_warps=4,enable_fp_fusion=False,
            )
        _native_winners[(m,)](
            ids,count,values,state['mask'],state['counts'],state['bad'],union_bad,
            groups,path.draft_targets if mapped else ids,done,tokens,
            n,cap,tr.next_power_of_2(cap),mapped,num_warps=4,
        )

    if_body(flag,rescore)
    return before_rescue


def execute_greedy_direct(path, if_body, state, done=None):
    """Use directed per-candidate rescore only on unresolved query rows.

    Requires rowwise screening (bad/count per row). The optional mapped draft
    bound-only fast path fills the same output and Done tensor before rescore.
    The stock path uses the full qualified M-row GEMM: changing its M could
    change rounding near an exact tie, even for just one unresolved row.
    """
    x, head = path.x, path.head
    m, n, d = path.m, path.n, path.d
    s = path.seed_count
    cap = min(path.capmax, MAX_DIRECT_CANDIDATES)
    if cap < s:
        raise ValueError('greedy direct candidate cap below seed count')
    mapped = path.draft_targets is not None
    if not mapped and not path.greedy_target:
        raise ValueError('greedy direct requires a token-only target or mapped draft')
    if x.dtype != torch.float16 or path.policy not in ('qualified','interval'):
        raise ValueError('greedy direct requires FP16 and a qualified/interval policy')
    tokens = path.draft_tokens if mapped else path.target_tokens
    device = x.device
    if done is None:
        done = torch.zeros(m, device=device, dtype=torch.bool)
    else:
        done.logical_and_(~path.force)
    from .draft_argmax import certify_greedy_intervals
    certify_greedy_intervals(path,state,done)
    keys = torch.empty((m, cap), device=device, dtype=torch.int32)
    lo = torch.empty_like(keys, dtype=torch.float32)
    hi = torch.empty_like(lo)
    flags = torch.empty((), device=device, dtype=torch.bool)
    enabled = path.enabled[-1:]
    before_direct=torch.empty((),device=device,dtype=torch.int32)
    _pending_rows[(1,)](done, state['bad'], state['terminal'], path.force,
                        enabled, flags, before_direct, path.route_counts,
                        m, tr.next_power_of_2(m), s, cap, num_warps=1)
    bd = tr.next_power_of_2(d)
    tile = min(4, max(1, 8192//bd))
    cta = min(32, tr.cdiv(cap, tile))

    def direct():
        _bound_candidates[(cta,m)](
            x, head.w, state['hn'], head.wn, state['seed'], state['seed_lower'],
            state['seed_upper'], state['terminal_ids'], state['terminal'],
            state['counts'], state['mask'], state['lower'], state['upper'],
            state['bad'], done, path.force, enabled, path.draft_targets if mapped else keys,
            keys, lo, hi, n, d, s, cap, head.acc, bd, tile, cta, mapped,
            num_warps=4, enable_fp_fusion=False,
        )
        _choose_winners[(m,)](
            keys,lo,hi,state['terminal'],state['counts'],state['bad'],done,
            path.force,enabled,tokens,s,cap,tr.next_power_of_2(cap),mapped,num_warps=4,
        )

    if_body(flags, direct)
    before_rescue=_native_rescue(path,if_body,state,done,tokens,mapped,enabled,before_direct)
    fallback = torch.empty((),device=device,dtype=torch.bool)
    _finish_direct[(1,)](done,path.route,fallback,before_rescue,path.route_counts,
                        m,tr.next_power_of_2(m),num_warps=1)
    path.used_capacity[0].copy_(torch.where(path.route>0,path.capmax,0))
    # Save the sparse certification mask for diagnostics and padded dispatch.
    path.greedy_done=done

    if mapped and getattr(path,'draft_rescue_q',0):
        from .draft_small_rescue import finish_small_draft
        finish_small_draft(path,if_body,state,done,fallback)

    def dense():
        if mapped:
            stock = path.stock_draft_tokens(x)
            tokens.copy_(torch.where(done,tokens,stock))
        else:
            stock_target_tokens(F.linear(x,head.w),tokens,path.fp64,done)

    if_body(fallback,dense)
    return tokens
