"""Run with torchrun --standalone --nproc-per-node=2 -m ...speculative_global_smoke.

Exercise the same captured NCCL MAX used by speculative target graphs,
including a rank-local force, bad/nonfinite seed bounds and padded rows.
"""
import torch
import torch.distributed as dist
import os
from .collective_graph import new_graph_group
from .global_threshold import share_cutoff


@torch.inference_mode()
def main():
    rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local);dev=torch.device('cuda',local)
    dist.init_process_group('nccl')
    group=new_graph_group(rank)
    graph=None
    try:
        t=torch.zeros(8,device=dev,dtype=torch.float32)
        bad=torch.zeros(8,device=dev,dtype=torch.int32)
        force=torch.zeros((),device=dev,dtype=torch.bool)
        actual=torch.full((),8,device=dev,dtype=torch.int32)
        side=torch.cuda.Stream(device=dev);side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):share_cutoff(t,bad,force,group,actual_m=actual)
        torch.cuda.current_stream(dev).wait_stream(side);torch.cuda.synchronize(dev)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):share_cutoff(t,bad,force,group,actual_m=actual)
        for real,forced_rank,bad_rank in ((8,-1,-1),(5,0,-1),(7,1,0),(8,-1,1),(3,-1,-1),(8,-1,-1)):
            vals=torch.arange(8,device=dev,dtype=torch.float32)+rank*10
            flags=torch.zeros_like(bad)
            if rank==bad_rank:flags[1]=1
            t.copy_(vals);bad.copy_(flags);force.fill_(rank==forced_rank);actual.fill_(real)
            graph.replay()
            expected=vals.clone()
            for i in range(real):
                if rank==forced_rank or (rank==bad_rank and i==1):continue
                other=1-rank
                if other==forced_rank or (other==bad_rank and i==1):continue
                expected[i]=max(i+rank*10,i+other*10)
            if not torch.equal(t,expected):raise RuntimeError(f'rank {rank} cutoff mismatch')
        if rank==0:print('TP2 Spec captured global cutoff comparisons: PASS (force, bad rows, padding, replay)',flush=True)
    finally:
        # A captured NCCL collective retains communicator resources until
        # the CUDA graph is destroyed. Release it before shutting down NCCL.
        torch.cuda.synchronize(dev)
        if graph is not None:
            graph.reset()
            del graph
        torch.cuda.synchronize(dev)
        if rank==0:print('TP2 Spec captured global cutoff: graph released; shutting down NCCL',flush=True)
        dist.destroy_process_group(group)
        dist.destroy_process_group()
    if rank==0:print('TP2 Spec captured global cutoff: PASS (including NCCL shutdown)',flush=True)


if __name__=='__main__':main()
