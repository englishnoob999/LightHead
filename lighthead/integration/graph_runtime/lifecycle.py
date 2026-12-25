"""Shared CUDA graph construction primitives, not replay dispatch.

Callers retain graph ownership, warmup count and order, pool selection,
collective admission and error handling. Each helper reproduces the existing
stream barriers and conditional-capture entry point without extra GPU work.
"""
from contextlib import contextmanager
from .conditional import capture_if


@contextmanager
def warmup_stream(device):
    import torch
    side=torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        yield side
    torch.cuda.current_stream(device).wait_stream(side)
    torch.cuda.synchronize(device)


def eager_branch(predicate,body):
    # Compile every conditional branch; never read the GPU predicate here.
    return body()


@contextmanager
def capture_branches(graph,*,pool=None):
    import torch
    options={} if pool is None else {'pool':pool}
    with torch.cuda.graph(graph,**options):
        yield lambda predicate,body:capture_if(graph,predicate,body)
