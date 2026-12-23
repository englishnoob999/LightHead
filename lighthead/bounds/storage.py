"""Storage for the dense screening state, shared across execution paths.

ZL/ZH are directed FP32 *partial accumulator* bounds. L/U are bounds on
the native 16-bit rounded final logit: every producer already rounds to
that exact dtype before intersecting or storing them. Widening these values
back to FP32 is lossless, so storing L/U in that dtype is lossless too.
"""
import os

CANDIDATE_NAMES=('zl','zh','lo','hi','src','dst')


def endpoint_dtype(native_dtype):
    import torch
    if os.getenv('LIGHTHEAD_BOUNDS_FP32','0')=='1':
        return torch.float32
    return native_dtype if native_dtype in (torch.float16,torch.bfloat16) else torch.float32


def candidate_buffers(m,n,device,native_dtype):
    import torch
    bound=endpoint_dtype(native_dtype)
    dtypes=(torch.float32,torch.float32,bound,bound,torch.int32,torch.int32)
    return tuple(torch.empty((m,n),device=device,dtype=dtype) for dtype in dtypes)


def sparse_initial_write_enabled(sparse_mask, serving):
    """Only serving paths with the terminal-list validator may leave dead
    vocabulary slots unwritten. Full audits and research callers keep the
    original dense interval tensors; opt out for performance A/B runs.
    """
    return bool(sparse_mask and serving and os.getenv('LIGHTHEAD_INITIAL_BOUNDS_DENSE','0')!='1')
