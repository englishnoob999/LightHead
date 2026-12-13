"""Exact hierarchical top-k seed selection; tie ordering may differ from torch."""
import torch

def select_seed(center,k,backend='torch'):
    if backend=='torch':return center.topk(k).indices
    if backend!='hierarchical':raise ValueError(backend)
    import triton as tr
    from .kernels import block_topk
    n=center.numel();block=1024
    if not 1<=k<=min(block,n):raise ValueError('hierarchical requires 1<=k<=1024')
    keys=torch.empty(tr.cdiv(n,block)*k,device=center.device,dtype=torch.int64)
    block_topk[(tr.cdiv(n,block),)](center,keys,n,k,block,num_warps=8)
    return (0xffffffff-(keys.topk(k).values&0xffffffff)).long()
