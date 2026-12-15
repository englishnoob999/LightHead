"""Explicit, fixed-address scratch arena for serial LightHead graph replays.

Only the caller-owned head scratch is aliased. Graph-private allocations,
outputs, sampling/RNG state, and counters remain independent. No allocation,
padding, copy or synchronization is added to replay. Views are created during
capture with their original contiguous logical shapes and a zero offset.
"""
import threading
from lighthead.integration.shape_policy import MAX_TP_SPEC_M


def resolve_workspace(requested, tp):
    """Default to shared on validated TP1; TP2 remains opt-in."""
    if requested is None:
        return 'shared' if tp == 1 else 'private'
    if requested not in ('private', 'shared'):
        raise ValueError('invalid workspace mode')
    return requested


class SharedWorkspace:
    NAMES = ('zl', 'zh', 'lo', 'hi', 'src', 'dst')

    def __init__(self, weight, max_m, max_capacity, lt_bytes):
        import torch
        n,d=weight.shape
        if not 1<=max_m<=MAX_TP_SPEC_M or not 1<=max_capacity<=n or lt_bytes<0:
            raise ValueError('invalid shared workspace geometry')
        self.n,self.d,self.max_m,self.max_capacity=n,d,max_m,max_capacity
        self.bounds={name:torch.empty((max_m,n),device=weight.device,
                         dtype=torch.int32 if name in ('src','dst') else torch.float32)
                     for name in self.NAMES}
        self.weights=torch.empty((max_capacity,d),device=weight.device,dtype=weight.dtype)
        self.lt=torch.empty(max(1,lt_bytes),device=weight.device,dtype=torch.uint8)
        self._owner=None

    def candidate_buffers(self,m,n):
        if not 1<=m<=self.max_m or n!=self.n:raise ValueError('shared candidate geometry mismatch')
        return tuple(self.bounds[name][:m] for name in self.NAMES)

    def gather(self,capacity,d):
        if not 1<=capacity<=self.max_capacity or d!=self.d:raise ValueError('shared gather geometry mismatch')
        return self.weights[:capacity]

    def admits(self,stream):
        """TP1: stick to one submitting thread/stream; others bypass the head.

        The runner already serializes submissions. This guard avoids aliasing
        across streams without CUDA events, waits or host device synchronization.
        Startup warmups are complete before the first live submission.
        """
        key=(threading.get_ident(),stream)
        if self._owner is None:self._owner=key
        return self._owner==key

    @property
    def bytes(self):
        return sum(t.numel()*t.element_size() for t in (*self.bounds.values(),self.weights,self.lt))
