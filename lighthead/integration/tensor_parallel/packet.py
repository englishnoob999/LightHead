"""One fixed-size int64 AllGather: [status, (global ID << 16)|native 16-bit payload ...]."""
def encode(keys,values,good,n):
    import torch
    if keys.shape!=values.shape or values.dtype not in (torch.float16,torch.bfloat16):raise ValueError('packet layout')
    valid=(keys>=0)&(keys<n)
    ids=torch.where(valid,keys,n).to(torch.int64)
    v=torch.where(valid,values,-torch.inf).contiguous().view(torch.int16).to(torch.int64)&65535
    payload=(ids<<16)|v
    return torch.cat((good.to(torch.int64).reshape(1,1).expand(keys.shape[0],1),payload),dim=1)

def decode(packet,n,cap,dtype=None):
    import torch
    dtype=torch.float16 if dtype is None else dtype
    if dtype not in (torch.float16,torch.bfloat16):raise ValueError('packet dtype')
    if packet.ndim!=2 or packet.shape[1]!=2*(cap+1) or packet.dtype!=torch.int64:raise ValueError('gathered packet layout')
    m=packet.shape[0];p=packet.reshape(m,2,cap+1);payload=p[:,:,1:].contiguous().reshape(m,2*cap)
    keys=(payload>>16).to(torch.int32);values=(payload&65535).to(torch.int16).view(dtype)
    # Check shard identity, sentinel and finite/invalid values. The existing sampler
    # also checks duplicates, count and malformed entries before it may commit.
    r=torch.arange(2,device=packet.device,dtype=torch.int32).repeat_interleave(cap).reshape(1,-1)
    valid=(keys>=r*(n//2))&(keys<(r+1)*(n//2))&torch.isfinite(values)
    pad=(keys==n)&torch.isneginf(values)
    good=(p[:,:,0]==1).all()&(valid|pad).all()&((payload>>16)==keys.to(torch.int64)).all()
    return keys,values,good.reshape(())
