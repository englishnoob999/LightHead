"""GPU routing for independently certified TP1 greedy target rows."""

import torch
import torch.nn.functional as F
import triton as tr
import triton.language as tl

from lighthead.bounds.directed.kernels import finite, native_rows
from lighthead.bounds.screening.kernels import union_compact
from lighthead.bounds.screening.sparse_union import compact as sparse_union,select_spec
from lighthead.integration.vllm.greedy_target import stock_target_tokens


@tr.jit
def _plan_rows(Count, RowCounts, RowBad, UnionBad, Force, Enabled, Flags,
               Groups, Recover, M: tl.constexpr, BLOCK: tl.constexpr,
               N: tl.constexpr, CAPS: tl.constexpr):
    count = tl.load(Count)
    usable = (count > 0) & (count <= N) & (tl.load(UnionBad) == 0) & ~tl.load(Force).to(tl.int1)
    selected = tl.full((), False, tl.int1)
    for i in tl.static_range(len(CAPS)):
        take = usable & ~selected & (count <= CAPS[i]) & tl.load(Enabled + i)
        tl.store(Flags + i, take)
        selected |= take

    first = 0
    second = 0
    cap: tl.constexpr = CAPS[-1]
    if usable & (count > cap) & tl.load(Enabled + len(CAPS) - 1):
        # The sum of per-row counts bounds each group's union, even when
        # several rows share candidates. Two retries bound the extra GEMMs.
        for row in range(M):
            size = tl.load(RowCounts + row)
            valid = (tl.load(RowBad + row) == 0) & (size > 0)
            group = -1
            if valid & (size <= cap - first):
                first += size
                group = 0
            elif valid & (size <= cap - second):
                second += size
                group = 1
            tl.store(Groups + row, group)
    else:
        lanes = tl.arange(0, BLOCK)
        tl.store(Groups + lanes, -1, lanes < M)
    tl.store(Recover, first > 0)
    tl.store(Recover + 1, second > 0)


@tr.jit
def _select_winners(Ids, Count, Logits, Mask, Rows, RowBad, UnionBad, Done,
                    Tokens, N: tl.constexpr, CAP: tl.constexpr, BLOCK: tl.constexpr,
                    GROUP: tl.constexpr):
    row = tl.program_id(0)
    count = tl.load(Count)
    if ((tl.load(Rows + row) == GROUP) & (tl.load(RowBad + row) == 0)
            & (tl.load(UnionBad) == 0) & (count > 0) & (count <= CAP)):
        column = tl.arange(0, BLOCK)
        active = (column < CAP) & (column < count)
        token = tl.load(Ids + column, active, N)
        valid = active & (token >= 0) & (token < N)
        keep = valid & tl.load(Mask + row * N + token, valid, False)
        value = tl.load(Logits + row * CAP + column, keep, -float("inf")).to(tl.float32)
        bad = (active & ~valid) | (keep & ~finite(value))
        maximum = tl.max(value, axis=0)
        winner = tl.min(tl.where(keep & (value == maximum), token, N), axis=0)
        if (winner < N) & (tl.sum(bad.to(tl.int32), axis=0) == 0):
            tl.store(Tokens + row * 3, winner)
            tl.store(Tokens + row * 3 + 1, winner)
            tl.store(Tokens + row * 3 + 2, winner)
            tl.store(Done + row, True)


@tr.jit
def _finish_rows(Done, Route, Fallback, M: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.arange(0, BLOCK)
    done = tl.load(Done + row, row < M, False)
    count = tl.sum(done.to(tl.int32), axis=0)
    tl.store(Route, tl.where(count == M, 1, tl.where(count > 0, 2, 0)))
    tl.store(Fallback, count < M)


def execute_rowwise_target(path, if_body, state):
    x, head = path.x, path.head
    m, n, capmax = path.m, path.n, path.capmax
    device = x.device
    row_bad = state["bad"]
    mask = state["mask"]
    done = torch.zeros(m, device=device, dtype=torch.bool)
    ids = torch.empty(capmax, device=device, dtype=torch.int32)
    count = torch.zeros(1, device=device, dtype=torch.int32)
    union_bad = torch.zeros_like(count)
    row_tile = tr.next_power_of_2(m)
    vocab_tile = min(64, 4096 // row_tile) if m > 16 else 256
    union_grid = (tr.cdiv(n, vocab_tile),)
    use_sparse=select_spec(path,state)

    def compact(rows, group):
        if use_sparse:
            sparse_union(state,ids,count,union_bad,n,m,capmax,rows=rows,group=group)
        else:
            union_compact[union_grid](
                mask, ids, count, union_bad, n, m, row_tile, capmax, vocab_tile,
                rows, group, num_warps=4,
            )

    def rescore(cap, rows, group):
        values = head.native_linear(x, path.gather(ids, count, cap, union_bad))
        if path.policy == "interval":
            native_rows[(cap, m)](
                x, head.w, head.wn, state["hn"], ids, count, mask, values,
                row_bad, row_bad, row_bad, n, path.d, cap, head.acc,
                tr.next_power_of_2(path.d), False, True, True, rows, group,
                num_warps=4, enable_fp_fusion=False,
            )
        _select_winners[(m,)](
            ids, count, values, mask, rows, row_bad, union_bad, done,
            path.target_tokens, n, cap, tr.next_power_of_2(cap), group, num_warps=4,
        )

    compact(row_bad, 0)
    path.used_capacity.zero_()
    path.packed_ids, path.packed_count = ids, count
    flags = torch.empty(len(path.active_caps), device=device, dtype=torch.bool)
    groups = torch.empty(m, device=device, dtype=torch.int32)
    recover = torch.empty(2, device=device, dtype=torch.bool)
    _plan_rows[(1,)](
        count, state["counts"], row_bad, union_bad, path.force, path.enabled,
        flags, groups, recover, m, row_tile, n, tuple(path.active_caps), num_warps=1,
    )
    for i, cap in enumerate(path.active_caps):
        def primary(cap=cap):
            rescore(cap, row_bad, 0)
            path.used_capacity[0].fill_(cap)
        if_body(flags[i], primary)

    for group in range(2):
        def retry(group=group):
            count.zero_()
            union_bad.zero_()
            compact(groups, group)
            rescore(capmax, groups, group)
            path.used_capacity[0].fill_(capmax)
        if_body(recover[group], retry)

    fallback = torch.empty((), device=device, dtype=torch.bool)
    _finish_rows[(1,)](done, path.route, fallback, m, row_tile, num_warps=1)

    def full_head():
        # Preserve the qualified M-row stock GEMM's arithmetic. Only rows
        # that still lack a certified winner read or reduce its logits.
        stock_target_tokens(F.linear(x, head.w), path.target_tokens, path.fp64, done)

    if_body(fallback, full_head)
    return path.target_tokens
