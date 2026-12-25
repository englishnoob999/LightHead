"""GPU routing for independently certified TP1 greedy target rows."""

import torch
import torch.nn.functional as F
import triton as tr
import triton.language as tl

from lighthead.bounds.directed.kernels import finite, native_rows
from lighthead.bounds.screening.union_dispatch import compact_candidates,select_spec
from lighthead.integration.vllm.greedy_target import stock_target_tokens
from .union_rescue import run_grouped_native_rescue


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
    use_sparse=select_spec(path,state)

    def compact(rows, group):
        compact_candidates(state,ids,count,union_bad,n,m,capmax,use_sparse=use_sparse,
                           rows=rows,group=group)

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
    run_grouped_native_rescue(path,state,row_bad,count,union_bad,if_body,
                              compact,rescore,path.active_caps,account_capacity=True)

    fallback = torch.empty((), device=device, dtype=torch.bool)
    _finish_rows[(1,)](done, path.route, fallback, m, row_tile, num_warps=1)

    def full_head():
        # Preserve the qualified M-row stock GEMM's arithmetic. Only rows
        # that still lack a certified winner read or reduce its logits.
        stock_target_tokens(F.linear(x, head.w), path.target_tokens, path.fp64, done)

    if_body(fallback, full_head)
    return path.target_tokens
