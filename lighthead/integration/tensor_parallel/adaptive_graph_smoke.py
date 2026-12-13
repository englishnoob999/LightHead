"""Two-rank full/support wire smoke, including multi-M composite replay.
Synthetic exact FP16 candidates; live audit still qualifies Humming and Native.
"""
import argparse,os
from datetime import timedelta


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch-sizes',type=int,nargs='+',default=[1,2,3,4,8,16])
    p.add_argument('--wire-capacity',type=int,default=32)
    p.add_argument('--candidate-capacity',type=int,choices=[64,128,256,512,1024],default=256)
    p.add_argument('--mode',choices=['full','support','both'],default='both')
    p.add_argument('--profile',action='store_true')
    a=p.parse_args();ms=sorted(set(a.batch_sizes));k=20;c=a.candidate_capacity;shard=2*c;n=2*shard
    if not ms or any(m<1 or m>16 for m in ms) or not k<=a.wire_capacity<c:p.error('invalid shape/support capacity')
    import torch
    import torch.distributed as dist
    from .collective_graph import CollectiveHeadGraph,new_graph_group
    from .sampler import DeferredSampler
    from .wire import encode_local,encode_local_support
    from .packet import decode
    from .sync_wire import payload,reference_ready
    from .strategies import select_graph
    from lighthead.sampling.sampler import BatchSampler
    if torch.cuda.device_count()!=2 or int(os.environ.get('WORLD_SIZE','0'))!=2:raise RuntimeError('use torchrun with two visible CUDA GPUs')
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);dev=torch.device('cuda',rank)
    dist.init_process_group('nccl',timeout=timedelta(seconds=180));group=new_graph_group(rank)

    class Synthetic:
        def __init__(self,m,kind):
            self.m=m;self.n=shard;self.kind=kind;self.packet_cap=c if kind=='full' else a.wire_capacity;self.graph=None
            self.x=torch.zeros((m,c),device=dev,dtype=torch.float16)
            self.force=torch.zeros((),device=dev,dtype=torch.bool)
            self.route=torch.zeros((),device=dev,dtype=torch.int32)
            self.packed_count=torch.full((1,),c,device=dev,dtype=torch.int32)
            self.stats=torch.zeros(3,device=dev,dtype=torch.int64)
            self.keys=torch.arange(c,device=dev,dtype=torch.int32).expand(m,-1).contiguous()
        def execute(self,if_body,warm=False):
            self.route.zero_();self.values=torch.full_like(self.x,-torch.inf,dtype=torch.float32)
            def selected():
                self.values.copy_(self.x);self.route.fill_(1)
            if_body(~self.force,selected)
            return encode_local(self.keys,self.values,self.route,shard,rank) if self.kind=='full' else encode_local_support(self.keys,self.values,self.route,shard,rank,k,self.packet_cap)

    def inputs(m,r,case):
        row=torch.arange(m,device=dev,dtype=torch.float32)[:,None]
        v=(torch.arange(c,device=dev,dtype=torch.float32)[None,:]*.25+r*.125+row*.5).expand(m,-1).clone()
        ids=torch.arange(c,device=dev,dtype=torch.int32).expand(m,-1).contiguous().clone()
        # local tie group (21 entries); support must keep every one.
        if case==1:v[:,c-k-1:c-k+1]=v[:,c-k:c-k+1].clone()
        # Large local tie group: support overflow, full must still succeed.
        if case==2 and r==1:v[:,:]=-2.+row*.5
        # Real padding with only K+3 valid slots, not malformed data.
        if case==3:ids[:,k+3:]=shard;v[:,k+3:]=-torch.inf
        # malformed non-finite real token -> both reject
        if case==4 and r==1:v[:,0]=float('nan')
        return v.half(),ids

    try:
        with torch.inference_mode():
            for kind in (('full','support') if a.mode=='both' else (a.mode,)):
                graphs={};refs={}
                for m in ms:
                    path=Synthetic(m,kind);sm=DeferredSampler(m,n,path.packet_cap,dev,k,1.,.6,sync_rows=m,graph=False,sync_allow_pad=True)
                    graph=CollectiveHeadGraph(path,sm,group,profile=a.profile)
                    graph.startup_check(inputs(m,rank,0)[0],rank)
                    graphs[m]=graph;refs[m]=BatchSampler(m,n,2*path.packet_cap,dev,k,1.,.6)
                # Exercise non-monotonic switching and return to previously captured graphs.
                for case in range(8):
                    for m in (ms+list(reversed(ms))):
                        g=graphs[select_graph(m,graphs)];path=g.path;sm=g.sampler;ref=refs[m]
                        x,keys=inputs(m,rank,case);path.keys.copy_(keys)
                        ids=torch.arange(m,device=dev,dtype=torch.int64);seeds=ids+1234+case;pos=ids+2**32
                        enabled=case!=5 or rank==0;force=case==6 and rank==1
                        if case==7 and rank==1:seeds=seeds+1
                        route=g.replay(enabled,x,ids,seeds,ids,pos,force_local=force)
                        expected=[0,3] if case in (5,7) else [1,3] if case in (4,6) or (case==2 and kind=='support') else [1,0]
                        if route[:2]!=expected:raise RuntimeError(f'{kind=} {case=} {m=} expected={expected} got={route}')
                        vote=torch.cat((torch.tensor(route[:2],device=dev,dtype=torch.int64),torch.where(sm.route==0,sm.token,-1)))
                        peers=[torch.empty_like(vote) for _ in range(2)];dist.all_gather(peers,vote)
                        if not torch.equal(peers[0],peers[1]):raise RuntimeError('route/token disagreement')
                        if expected!=[1,0]:continue
                        raw=g.packet_for_audit();pc=path.packet_cap
                        if not bool(reference_ready(raw,m,pc).item()):raise RuntimeError('metadata mismatch')
                        keys,vals,good=decode(payload(raw,m,pc),n,pc)
                        if not bool(good.item()):raise RuntimeError('wire invalid')
                        full=torch.full((m,n),-1000.,device=dev,dtype=torch.float16)
                        for r in (0,1):
                            values,local_ids=inputs(m,r,case)
                            valid=local_ids<shard;rr,cc=torch.where(valid)
                            full[rr,r*shard+local_ids[rr,cc].long()]=values[rr,cc]
                        valid=keys<n;rr,cc=torch.where(valid)
                        if not torch.equal(vals[rr,cc].view(torch.int16),full[rr,keys[rr,cc].long()].view(torch.int16)):raise RuntimeError('FP16 bits changed')
                        merged=torch.full_like(full,-torch.inf);merged[rr,keys[rr,cc].long()]=vals[rr,cc]
                        for r in (0,1):
                            local=full[:,r*shard:(r+1)*shard]
                            keep_local=local>=local.topk(k,dim=1).values[:,-1:]
                            if bool((keep_local&~torch.isfinite(merged[:,r*shard:(r+1)*shard])).any().item()):raise RuntimeError('local cutoff support omitted')
                        keep=full>=full.topk(k,dim=1).values[:,-1:]
                        if bool((keep&~torch.isfinite(merged)).any().item()):raise RuntimeError('global support omitted')
                        ref.seeds.copy_(seeds);ref.pos.copy_(pos);ref.native(full)
                        if not torch.equal(sm.token,ref.token) or not torch.equal(sm.materialize(sm.keys).view(torch.int32),ref.filtered.view(torch.int32)):raise RuntimeError('Native sampler mismatch')
                torch.cuda.synchronize(dev);dist.barrier()
                if rank==0:print(f'{kind}: exact M {ms}, dynamic replay, cutoff ties, overflow, padding, bypass, asymmetric fallback, RNG and Native sampler PASS',flush=True)
                # Keep the graph objects alive until all ranks finish their replay.
                del graphs,refs,g,path,sm,ref,graph
                torch.cuda.synchronize(dev);dist.barrier()
        if rank==0:print('TP2 adaptive/full collective graph smoke PASS',flush=True)
    finally:
        dist.destroy_process_group(group);dist.destroy_process_group()

if __name__=='__main__':main()
