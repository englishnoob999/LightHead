"""TP2 representative sampler: fixed wire, exact-M local graphs, rank-zero sampling.
No communication in a CUDA conditional node. Both ranks always gather and
broadcast before choosing a stock bypass or a distributed full-head fallback.
"""
import torch
import torch.distributed as dist


def lengths_for_wave(count,length):
    """Stagger completion times while retaining the configured maximum length."""
    if count<1 or length<1:raise ValueError('invalid workload geometry')
    return [max(1,(j+1)*length//count) for j in range(count)]


def pack(out,packet,m,k):
    if out.ndim!=1 or (out.numel()-1)%(k+1) or out.dtype!=torch.int64:raise ValueError('representative wire shape')
    rows=(out.numel()-1)//(k+1)
    if m<0 or m>rows or (m and (packet is None or tuple(packet.shape)!=(m,k+1) or packet.dtype!=out.dtype or packet.device!=out.device)) or (not m and packet is not None):raise ValueError('representative active shape')
    out.zero_();out[0].fill_(m)
    if m:out[1:1+m*(k+1)].copy_(packet.reshape(-1))
    return out


def merge(peers,m,k):
    """GPU-only readiness and original row-major two-shard packet."""
    if len(peers)!=2 or m<1 or peers[0].shape!=peers[1].shape or 1+m*(k+1)>peers[0].numel():raise ValueError('representative gather geometry')
    a,b=peers
    ready=(a[0]==m)&(b[0]==m)
    packet=torch.cat((a[1:1+m*(k+1)].view(m,k+1),b[1:1+m*(k+1)].view(m,k+1)),1)
    return ready,packet


def commit(out,ready,m,route,token):
    """Header [active M (0=bypass), route], then tokens; no host read."""
    if not 1<=m<=out.numel()-2 or token.numel()!=m:raise ValueError('representative result shape')
    out.zero_();out[0].copy_(ready.to(torch.int64)*m)
    out[1].copy_(torch.where(ready,route.to(torch.int64),3))
    out[2:2+m].copy_(torch.where(ready&((route==0)|(route==1)),token.reshape(-1).long(),-1))
    return out


class Representative:
    def __init__(self,rank,rows,k,device,group):
        if dist.get_world_size(group)!=2 or dist.get_rank(group)!=rank or rank not in (0,1):raise ValueError('representative requires two TP ranks in shard order')
        self.rank=rank;self.rows=rows;self.k=k;self.group=group;self.root=dist.get_global_rank(group,0)
        self.wire=torch.zeros(1+rows*(k+1),dtype=torch.int64,device=device)
        self.peers=[torch.empty_like(self.wire) for _ in range(2)] if rank==0 else None
        self.control=torch.zeros(rows+2,dtype=torch.int64,device=device)
        self.gathered=None

    def exchange(self,packet,m,sampler=None,seeds=None,pos=None):
        # All ranks execute this exact transport sequence even if one cannot
        # use the fast path or the local scheduler reports a different M.
        pack(self.wire,packet,m,self.k)
        dist.gather(self.wire,gather_list=self.peers,dst=self.root,group=self.group)
        self.gathered=None
        if self.rank==0:
            if m:
                if sampler is None or sampler.m!=m:raise RuntimeError('missing representative sampler graph')
                ready,self.gathered=merge(self.peers,m,self.k)
                token=sampler.run(self.gathered,seeds,pos)
                commit(self.control,ready,m,sampler.route,token)
            else:self.control.zero_();self.control[1].fill_(3)
        dist.broadcast(self.control,src=self.root,group=self.group)
        # Only the common decision must reach the host. Token IDs stay on GPU.
        active,route=self.control[:2].tolist()
        if active and active!=m:raise RuntimeError('representative active shape disagrees with local scheduler')
        return active,route,self.control[2:2+active].clone()

    def audit_packet(self,m):
        # Extra collective in validation only, to audit both local shard masks.
        if self.rank!=0:self.gathered=torch.empty((m,2*(self.k+1)),device=self.wire.device,dtype=torch.int64)
        dist.broadcast(self.gathered,src=self.root,group=self.group)
        return self.gathered

    def fallback_token(self,token,m):
        # Both ranks already ran original distributed projection. Only root
        # sampled; keep the real native token dtype/shape on return.
        buf=self.control[2:2+m]
        if self.rank==0:buf.copy_(token.reshape(-1))
        dist.broadcast(buf,src=self.root,group=self.group)
        return buf.clone()
