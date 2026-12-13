"""Shape control for the initial native rescore. Padded rows are never candidates."""
import torch
import torch.nn.functional as F


def resolve_shapes(counts, rows, sample_k, vocab, backend):
    """0 rows means exact candidate count. Invalid cross-products are excluded."""
    if not counts or not rows or min(counts)<sample_k or max(counts)>vocab or min(rows)<0 or max(rows)>vocab:
        raise ValueError('invalid seed candidates or padded rows')
    if backend=='hierarchical' and max(counts)>1024:
        raise ValueError('hierarchical seed candidate limit is 1024')
    pairs=list(dict.fromkeys((c,r or c) for c in counts for r in rows if (r or c)>=c))
    if not pairs:raise ValueError('no valid seed shape pairs')
    return pairs


def seed_native(x,w,seed,rows=0,gather='fused',mark=None):
    k=seed.numel();rows=rows or k;n,d=w.shape
    if not 0<k<=rows<=n:raise ValueError('invalid seed shape')
    if rows==k:
        ww=w.index_select(0,seed)
    elif gather=='torch':
        ww=F.pad(w.index_select(0,seed),(0,0,0,rows-k))
    elif gather=='fused':
        import triton as tr
        from lighthead.kernels.rescore.kernels import gather_rows
        ww=torch.empty((rows,d),device=w.device,dtype=w.dtype)
        count=torch.full((1,),k,device=w.device,dtype=torch.int32)
        # gather_rows masks loads from ids beyond k and writes zero padding.
        gather_rows[(rows,1)](w,seed,count,ww,d,rows,rows,tr.next_power_of_2(d),num_warps=4)
    else:raise ValueError(gather)
    if mark:mark('seed_gather')
    v=F.linear(x,ww).flatten()[:k]
    if mark:mark('seed_linear')
    return v
