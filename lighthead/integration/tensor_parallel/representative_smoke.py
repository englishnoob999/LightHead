"""Two-rank transport / representative-only CUDA sampler smoke.
CPU mode tests the real Gloo gather/broadcast protocol with an exact synthetic
sampler. CUDA mode uses NCCL, the real fused wire, and the real sampler Graph.
Neither mode substitutes for model-specific live audit of the local Head.
"""
import argparse,os
from datetime import timedelta
import torch
import torch.distributed as dist
from .representative import Representative
from .local_topk import reference_packet


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch-sizes',nargs='+',type=int,default=[1,2,3,4,8,16]);p.add_argument('--cpu',action='store_true');a=p.parse_args()
    ms=sorted(set(a.batch_sizes));k=20;n=256;s=n//2;c=64
    if not ms or min(ms)<1 or max(ms)>16 or int(os.environ.get('WORLD_SIZE','0'))!=2:p.error('use torchrun with two ranks and M=1..16')
    rank=int(os.environ['LOCAL_RANK']);dev=torch.device('cpu' if a.cpu else f'cuda:{rank}')
    if not a.cpu:torch.cuda.set_device(dev)
    dist.init_process_group('gloo' if a.cpu else 'nccl',timeout=timedelta(seconds=120));group=dist.group.WORLD
    try:
        with torch.inference_mode():
            transport=Representative(rank,max(ms),k,dev,group)
            if a.cpu:
                from .packet import decode
                class Synthetic:
                    def __init__(self,m):self.m=m;self.route=torch.zeros((),dtype=torch.int32,device=dev)
                    def run(self,p,seeds,pos):
                        keys,values,good=decode(p,n,k);self.route.copy_(torch.where(good,0,3));return keys.gather(1,values.argmax(1,keepdim=True)).flatten().long()
                samplers={m:Synthetic(m) for m in ms} if rank==0 else {}
            else:
                from .sampler import DeferredSampler
                from lighthead.sampling.sampler import BatchSampler
                from .wire import encode_local_topk
                samplers={m:DeferredSampler(m,n,k,dev,k,1.,.6) for m in ms} if rank==0 else {}
            # Deliberately alternate shapes, include one-sided bypass and local
            # rejection, and prove recovery without recapturing any graph.
            sequence=[max(ms),min(ms),*ms[::-1],*ms,max(ms)]
            for step,m in enumerate(sequence):
                ids=torch.arange(c,device=dev,dtype=torch.int32).expand(m,-1).contiguous()
                seeds=torch.arange(m,device=dev,dtype=torch.int64)+1299+step;pos=seeds+2**32
                vals=(2*ids.float()+rank+step).half()
                for case in range(5):
                    actual=m if case!=1 or rank==0 else 0
                    if case==2 and rank==0:actual=0
                    if case==3 and rank==1:actual=next((v for v in ms if v!=m),0)
                    rejected=case==4 and rank==1
                    local_ids=torch.arange(c,device=dev,dtype=torch.int32).expand(actual,-1).contiguous()
                    local_vals=(2*local_ids.float()+rank+step).half()
                    route=torch.tensor(int(not rejected),device=dev,dtype=torch.int32)
                    packet=None
                    if actual:packet=reference_packet(local_ids,local_vals,route,s,rank,k) if a.cpu else encode_local_topk(local_ids,local_vals.float(),route,s,rank,k)
                    active,r,token=transport.exchange(packet,actual,samplers.get(actual),seeds[:actual] if rank==0 else None,pos[:actual] if rank==0 else None)
                    if case in (1,2,3):
                        assert active==0 and r==3,(step,case,active,r);continue
                    if case==4:
                        assert active==m and r>=2,(step,case,active,r)
                        token=transport.fallback_token(torch.arange(m,device=dev)+13,m)
                        assert torch.equal(token,torch.arange(m,device=dev)+13);continue
                    assert active==m and r in (0,1),(step,case,active,r)
                    gathered=transport.audit_packet(m);expected=torch.cat([reference_packet(ids,(2*ids.float()+j+step).half(),torch.tensor(1,device=dev),s,j,k) for j in (0,1)],1)
                    assert torch.equal(gathered,expected)
                    if a.cpu:assert torch.equal(token,torch.full((m,),s+c-1,device=dev,dtype=torch.int64))
                    else:
                        full=torch.full((m,n),-1000.,device=dev,dtype=torch.float16)
                        for j in (0,1):full[:,j*s:j*s+c]=(2*ids.float()+j+step).half()
                        native=BatchSampler(m,n,2*k,dev,k,1.,.6);native.seeds.copy_(seeds);native.pos.copy_(pos);native.native(full)
                        assert torch.equal(token,native.token.reshape(-1)),(step,rank,m)
            if rank==0:print('representative dynamic-M transport / asymmetric bypass / fallback / recovery PASS',flush=True)
    finally:dist.destroy_process_group()

if __name__=='__main__':main()
