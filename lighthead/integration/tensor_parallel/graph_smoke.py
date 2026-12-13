"""Two-GPU NCCL capture smoke, using the real packet and compact sampler kernels.

Run under torchrun, before starting the model benchmark. Synthetic local logits
exercise a CUDA conditional node before the collective. This does not qualify
Humming or cuBLASLt against the real model; the subsequent live audit does.
"""
import argparse
from datetime import timedelta
import os


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch-sizes',nargs='+',type=int,default=[1,2,4,8,16])
    p.add_argument('--sample-k',type=int,default=20)
    p.add_argument('--temperature',type=float,default=.6)
    a=p.parse_args()
    if not 1<=a.sample_k<=64 or any(m<1 or m>16 for m in a.batch_sizes):p.error('unsupported smoke shape')
    import torch
    import torch.distributed as dist
    if not torch.cuda.is_available() or torch.cuda.device_count()!=2 or int(os.environ.get('WORLD_SIZE','0'))!=2:
        raise RuntimeError('use torchrun with two visible CUDA GPUs')
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);dev=torch.device('cuda',rank)
    from .collective_graph import CollectiveHeadGraph,new_graph_group
    from .wire import encode_local_topk
    from .sampler import DeferredSampler
    from .sync_wire import payload,reference_ready
    from .local_topk import reference_packet
    from lighthead.sampling.sampler import BatchSampler
    dist.init_process_group('nccl',timeout=timedelta(seconds=180))
    group=new_graph_group(rank)

    class SyntheticLocalPath:
        def __init__(self,m,k):
            self.m=m;self.n=128;self.packet_cap=k;self.graph=None
            self.x=torch.zeros((m,64),device=dev,dtype=torch.float16)
            self.force=torch.zeros((),device=dev,dtype=torch.bool)
            self.route=torch.zeros((),device=dev,dtype=torch.int32)
            self.packed_count=torch.full((1,),64,device=dev,dtype=torch.int32)
            self.stats=torch.zeros(3,device=dev,dtype=torch.int64)
            self.keys=torch.arange(64,device=dev,dtype=torch.int32).expand(m,-1).contiguous()
        def execute(self,if_body,warm=False):
            self.route.zero_();self.values=torch.full_like(self.x,-torch.inf,dtype=torch.float32)
            def selected():
                self.values.copy_(self.x);self.route.fill_(1)
            if_body(~self.force,selected)
            return encode_local_topk(self.keys,self.values,self.route,self.n,rank,self.packet_cap)

    def consensus(route,token):
        vote=torch.cat((torch.tensor(route[:2],device=dev,dtype=torch.int64),torch.where(torch.tensor(route[1]==0,device=dev),token.reshape(-1),-1)))
        other=[torch.empty_like(vote) for _ in range(2)]
        dist.all_gather(other,vote)
        if not torch.equal(other[0],other[1]):raise RuntimeError('rank route/token disagreement in smoke')

    try:
        with torch.inference_mode():
            for m in sorted(set(a.batch_sizes)):
                k=a.sample_k;n=256
                path=SyntheticLocalPath(m,k)
                # p=1 makes the nominal case a strict top-k certificate. Live
                # evaluation separately checks the requested p=0.95 path.
                sm=DeferredSampler(m,n,k,dev,k,1.,a.temperature,sync_rows=m,graph=False)
                native=BatchSampler(m,n,2*k,dev,k,1.,a.temperature)
                g=CollectiveHeadGraph(path,sm,group)
                ids=torch.arange(m,device=dev,dtype=torch.int64);reverse=ids.flip(0).contiguous()
                xbase=(2*torch.arange(64,device=dev,dtype=torch.float32)[None,:]+8*ids[:,None]).half()
                g.startup_check((xbase+rank).half(),rank)
                for case in range(7):
                    # Different inputs, request ordering, seeds and positions
                    # must be staged correctly into the SAME captured graph.
                    x=(xbase+rank+case).half();seeds=(ids+18701+case*37);pos=ids+2**32+case
                    enabled=case!=1 or rank==0
                    force_local=case==2 and rank==1
                    if case==3 and rank==1:seeds=seeds+1
                    if case==4 and rank==1:pos=pos+1
                    route=g.replay(enabled,x,reverse,seeds,reverse,pos,force_local=force_local)
                    consensus(route,sm.token)
                    if case in (1,3,4):
                        if route[:2]!=[0,3]:raise RuntimeError(f'expected shared bypass: {case=} {route=}')
                        continue
                    if case==2:
                        if route[:2]!=[1,3]:raise RuntimeError(f'expected shared head fallback: {route=}')
                        continue
                    if route[:2]!=[1,0]:raise RuntimeError(f'expected certified fast path: {case=} {route=}')
                    # Actual captured rank-major bytes -> existing row-major
                    # reference. Use the two known synthetic shards, not a
                    # second candidate approximation or a different RNG.
                    full=torch.full((m,n),-1000.,device=dev,dtype=torch.float16);packets=[]
                    for r in (0,1):
                        vals=(xbase+r+case).half().index_select(0,reverse)
                        full[:,r*128:r*128+64]=vals
                        packets.append(reference_packet(path.keys,vals,torch.tensor(1,device=dev),128,r,k))
                    wire=g.packet_for_audit()
                    if not bool(reference_ready(wire,m,k).item()):raise RuntimeError('wire metadata mismatch')
                    # Tie-free synthetic rows give identical ordered Top-k.
                    if not torch.equal(payload(wire,m,k),torch.cat(packets,1)):raise RuntimeError('captured gather layout/payload mismatch')
                    native.seeds.copy_(seeds[reverse]);native.pos.copy_(pos[reverse]);native.native(full)
                    if not torch.equal(sm.token,native.token) or not torch.equal(sm.materialize(sm.keys).view(torch.int32),native.filtered.view(torch.int32)):
                        raise RuntimeError('captured sampler differs from dense reference')
                if rank==0:print(f'M={m}: NCCL captured graph, bypass, asymmetric fallback, RNG metadata, Native sampler PASS',flush=True)
                # Synchronize before destroying each graph and beginning the
                # next collective capture on the same communicator.
                torch.cuda.synchronize(dev);dist.barrier();del g,sm,path,native
        if rank==0:print('TP2 collective CUDA Graph smoke PASS',flush=True)
    finally:
        # On an assertion, peers time out rather than enter unmatched work.
        dist.destroy_process_group(group);dist.destroy_process_group()

if __name__=='__main__':main()
