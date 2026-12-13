"""CPU/GPU Torch reference for the fixed-width rank-local Top-k wire contract.

The local certificate contains every row >= the true local kth value. The
native filter retains cutoff ties, so reject any packet that would cut one.
Only the wire is truncated; the original FP16 rescore capacity is unchanged.
"""
def reference_packet(keys, values, route, n, rank, k):
    import torch
    if keys.ndim != 2 or keys.shape != values.shape or not 1 <= k <= keys.shape[1]:
        raise ValueError('local top-k geometry')
    v = values.half()
    valid = (keys >= 0) & (keys < n) & torch.isfinite(v)
    pad = (keys == n) & torch.isneginf(v)
    z = torch.where(valid, v, -torch.inf)
    top, order = z.topk(min(k+1, keys.shape[1]), dim=1, sorted=True)
    good = (route == 1) & (valid | pad).all(dim=1) & (valid.sum(dim=1) >= k)
    if keys.shape[1] > k:
        good = good & (top[:, k-1] > top[:, k])
    ids = keys.gather(1, order[:, :k]).to(torch.int64) + rank*n
    # Each row has its own status, unlike the older all-or-nothing encode helper.
    ids = torch.where(good[:, None], ids, 2*n)
    selected = torch.where(good[:, None], top[:, :k], -torch.inf)
    bits = selected.contiguous().view(torch.int16).to(torch.int64) & 65535
    return torch.cat((good.to(torch.int64)[:, None], (ids << 16) | bits), dim=1)


def reference_support_packet(keys,values,route,n,rank,k,width):
    import torch
    if keys.ndim!=2 or keys.shape!=values.shape or not 1<=k<=width<=keys.shape[1]:raise ValueError('support geometry')
    v=values.half();valid=(keys>=0)&(keys<n)&torch.isfinite(v)
    pad=(keys==n)&torch.isneginf(v)
    z=torch.where(valid,v,-torch.inf);top,order=z.sort(dim=1,descending=True)
    keep=valid&(z>=top[:,k-1:k]);count=keep.sum(1)
    good=(route==1)&(valid|pad).all(1)&(count>=k)&(count<=width)
    send=good[:,None]&(torch.arange(width,device=keys.device)[None,:]<count[:,None])
    ids=torch.where(send,keys.gather(1,order[:,:width]).long()+rank*n,2*n)
    selected=torch.where(send,top[:,:width],-torch.inf)
    return torch.cat((good.long()[:,None],(ids<<16)|(selected.contiguous().view(torch.int16).long()&65535)),1)
