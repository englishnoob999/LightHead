"""Shared capture-time dispatch for candidate unions.

The caller owns buffers, predicate, row labels, and overflow/fallback policy.
This function emits the existing sparse-list or dense-mask CUDA kernels;
it performs no device read, allocation (other than the existing sparse
bitset), extra kernel, or replay-time dispatch. Dense tile overrides and
legacy grouped padding semantics are intentionally preserved.
"""
import triton as tr

from .kernels import union_compact
from .sparse_union import compact as sparse_union, enabled, select_spec


def ordinary_sparse_enabled(head):
    return enabled() and getattr(head, 'sparse_initial_store', False)


def compact_candidates(state, ids, count, bad, n, m, cap, *,
                       use_sparse, actual_m=None, rows=None, group=None,
                       dense_tile=None, dense_uses_actual_m=True,
                       dense_rows=None, dense_group=None):
    """Emit precisely one of the existing candidate-union implementations.

    Sparse boolean pending masks use group=None, while the dense kernel
    requires integer row labels. The ordinary direct caller supplies its
    existing integer labels explicitly (no extra conversion launches).
    Spec grouped callers already exclude inactive rows in their labels and
    deliberately retain their original unmasked dense specialization.
    """
    if use_sparse:
        sparse_union(state, ids, count, bad, n, m, cap, actual_m,
                     rows=rows, group=group)
        return
    rb=tr.next_power_of_2(m)
    vb=dense_tile if dense_tile is not None else (min(64,4096//rb) if m>16 else 256)
    labels=rows if dense_rows is None else dense_rows
    label=group if dense_group is None else dense_group
    union_compact[(tr.cdiv(n,vb),)](
        state['mask'], ids, count, bad, n, m, rb, cap, vb,
        labels, -1 if label is None else label,
        ActualM=actual_m if dense_uses_actual_m else None, num_warps=4)
