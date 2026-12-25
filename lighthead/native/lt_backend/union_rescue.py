"""Capture-time common Native union capacity planning and grouped recovery."""
import torch
import triton as tr
import triton.language as tl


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


def run_grouped_native_rescue(path,state,row_bad,count,union_bad,if_body,compact,rescore,caps,*,account_capacity=False):
    """Shared flat CUDA-IF capture for qualified Native candidate unions.

    Initial compaction and final output ownership stay with each caller.
    The planner tries one qualified column capacity, then at most two
    disjoint row groups on overflow. No row count is read on CPU.
    All callbacks execute only at graph construction or eager warmup.
    """
    m,n=path.m,path.n
    dev=path.x.device
    caps=tuple(caps)
    flags=torch.empty(len(caps),device=dev,dtype=torch.bool)
    groups=torch.empty(m,device=dev,dtype=torch.int32)
    recover=torch.empty(2,device=dev,dtype=torch.bool)
    _plan_rows[(1,)](count,state['counts'],row_bad,union_bad,path.force,path.enabled,
                    flags,groups,recover,m,tr.next_power_of_2(m),n,caps,num_warps=1)
    for i,cap in enumerate(caps):
        def primary(cap=cap):
            rescore(cap,row_bad,0)
            if account_capacity:path.used_capacity[0].fill_(cap)
        if_body(flags[i],primary)
    for group in range(2):
        def retry(group=group):
            count.zero_();union_bad.zero_()
            compact(groups,group)
            rescore(caps[-1],groups,group)
            if account_capacity:path.used_capacity[0].fill_(caps[-1])
        if_body(recover[group],retry)


