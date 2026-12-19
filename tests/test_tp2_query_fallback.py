"""Run with pytest on a CUDA/Triton worker; no model or NCCL needed."""
import pytest

torch=pytest.importorskip('torch')
if not torch.cuda.is_available():
    pytest.skip('requires CUDA',allow_module_level=True)
pytest.importorskip('triton')

from lighthead.integration.tensor_parallel.query_fallback import (
    QueryFallbackPath,buckets,
)
from lighthead.integration.tensor_parallel.sync_kernels import attach_metadata, decode_sync


class Head:
    sample_k=2
    def __init__(self,counts,bad,device='cuda'):
        self.n=64;self.d=32
        # Exact integer dot products, no accumulation/rounding ambiguity.
        self.w=torch.arange(self.n,device=device,dtype=torch.float16)[:,None].expand(-1,self.d).contiguous()
        self.counts=counts;self.bad=bad
    def native_linear(self,x,w):
        return torch.nn.functional.linear(x,w)
    def candidates_dynamic(self,x,*args,**kwargs):
        m=x.shape[0];n=self.n;dev=x.device
        seed=torch.arange(n-4,n,device=dev,dtype=torch.int64).expand(m,-1).contiguous()
        terminal=torch.zeros((m,n),device=dev,dtype=torch.int32)
        mask=torch.zeros((m,n),device=dev,dtype=torch.bool)
        mask[:,n-4:]=True
        for row,c in enumerate(self.counts):
            # Disjoint extras from the low-logit part; the top two are seeds.
            terminal[row,:c]=torch.arange(row*10,row*10+c,device=dev,dtype=torch.int32)
            mask[row,row*10:row*10+c]=True
        count=torch.tensor(self.counts,device=dev,dtype=torch.int32)
        return dict(seed=seed,seed_values=self.native_linear(x,self.w).gather(1,seed).float(),
                    terminal_ids=terminal,terminal=count,counts=count+4,mask=mask,
                    bad=torch.tensor(self.bad,device=dev,dtype=torch.int32))


def run_path(head,rank,cap=16,force=False,graph=False):
    x=torch.ones((4,head.d),device='cuda',dtype=torch.float16)
    path=QueryFallbackPath(head,x,[16,cap],cap,4,None,rank=rank,dynamic=False)
    path.rescue_cap=8
    path.force.fill_(force)
    if not graph:
        packet=path.execute(lambda p,fn:fn() if bool(p.item()) else None).clone()
    else:
        from lighthead.integration.graph_runtime.conditional import capture_if
        side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            path.execute(lambda p,fn:fn(),warm=True)
        torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
        g=torch.cuda.CUDAGraph()
        if not hasattr(g,'begin_capture_to_if_node'):pytest.skip('conditional capture unavailable')
        with torch.cuda.graph(g):
            packet=path.execute(lambda p,fn:capture_if(g,p,fn))
        g.replay();packet=packet.clone()
    return packet,path


@pytest.mark.parametrize('graph',[False,True])
def test_mixed_sparse_dense(graph):
    # Union overflow, two short valid lists, one long list, one invalid row.
    a,_=run_path(Head([1,2,10,0],[0,0,0,1]),0,graph=graph)
    assert a[:,0].tolist()==[2,2,3,3]
    ids=a[:,1:]>>16
    assert ids[:,:2].tolist()==[[63,62]]*4
    bits=(a[:,1:]&65535).to(torch.int16).view(torch.float16)
    assert bits[:,:2].tolist()==[[63*32,62*32]]*4


def test_union_and_asymmetric_status_decode():
    a,_=run_path(Head([0,0,0,0],[0,0,0,0]),0)
    b,_=run_path(Head([1,2,10,0],[0,0,0,1]),1)
    assert a[:,0].tolist()==[1]*4
    m,w=4,4
    seeds=torch.arange(m,device='cuda',dtype=torch.int64)
    wires=[]
    for p in (a,b):
        out=torch.empty((m,w+4),device='cuda',dtype=torch.int64)
        wires.append(attach_metadata(p,seeds,seeds,seeds,seeds,out))
    gathered=torch.cat(wires,dim=0)
    keys=torch.empty((m,2*w),device='cuda',dtype=torch.int32)
    values=torch.empty_like(keys,dtype=torch.float32)
    kind=torch.empty(m,device='cuda',dtype=torch.int32)
    good,ready=decode_sync(gathered,keys,values,seeds,seeds.clone(),128,w,rank_major=True,topk=2,allow_pad=True,row_kind=kind)
    assert bool(good) and bool(ready)
    assert kind.tolist()==[2,2,3,3]
    # Strict wire contract remains unchanged and rejects rescue statuses.
    strict,_=decode_sync(gathered,keys,values,seeds,seeds.clone(),128,w,rank_major=True,topk=2,allow_pad=True)
    assert not bool(strict)


def test_force_and_buckets():
    assert buckets(1)==[1]
    assert buckets(5)==[1,2,4,5]
    packet,_=run_path(Head([1,2,10,0],[0,0,0,1]),0,force=True)
    assert packet[:,0].tolist()==[0]*4
