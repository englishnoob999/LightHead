"""Run with pytest on a CUDA/Triton worker; no model or NCCL needed."""
import pytest

torch=pytest.importorskip('torch')
if not torch.cuda.is_available():
    pytest.skip('requires CUDA',allow_module_level=True)
pytest.importorskip('triton')

from lighthead.integration.tensor_parallel.query_fallback import (
    buckets,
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


def run_path(head,rank,cap=16,force=False,graph=False,mode='direct_fused',rescue_cap=8,x=None):
    if x is None:x=torch.ones((4,head.d),device='cuda',dtype=torch.float16)
    from lighthead.integration.tensor_parallel.query_optimized import OptimizedQueryFallbackPath
    path=OptimizedQueryFallbackPath(head,x,[16,cap],cap,4,None,rank=rank,dynamic=False,query_mode=mode)
    path.rescue_cap=rescue_cap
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
    # Two short valid lists, one over-capacity list, one invalid row.
    a,_=run_path(Head([1,2,10,0],[0,0,0,1]),0,graph=graph)
    assert a[:,0].tolist()==[2,2,3,3]
    ids=a[:,1:]>>16
    assert ids[:,:2].tolist()==[[63,62]]*4
    bits=(a[:,1:]&65535).to(torch.int16).view(torch.float16)
    assert bits[:,:2].tolist()==[[63*32,62*32]]*4


def test_asymmetric_status_decode():
    a,_=run_path(Head([0,0,0,0],[0,0,0,0]),0)
    b,_=run_path(Head([1,2,10,0],[0,0,0,1]),1)
    assert a[:,0].tolist()==[2]*4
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

class WinningTerminalHead(Head):
    def candidates_dynamic(self,x,*args,**kwargs):
        m=x.shape[0];n=self.n;dev=x.device
        seed=torch.arange(4,device=dev,dtype=torch.int64).expand(m,-1).contiguous()
        terminal=torch.zeros((m,n),device=dev,dtype=torch.int32)
        mask=torch.zeros((m,n),device=dev,dtype=torch.bool);mask[:,:4]=True
        for r,c in enumerate(self.counts):
            terminal[r,:c]=torch.arange(n-c,n,device=dev,dtype=torch.int32)
            mask[r,n-c:]=True
        count=torch.tensor(self.counts,device=dev,dtype=torch.int32)
        return dict(seed=seed,seed_values=self.native_linear(x,self.w).gather(1,seed).float(),
                    terminal_ids=terminal,terminal=count,counts=count+4,mask=mask,
                    bad=torch.tensor(self.bad,device=dev,dtype=torch.int32))


@pytest.mark.parametrize('graph',[False,True])
def test_nonseed_winners_and_complete_packet(graph):
    # Include zero, short, exact fused-width and longer lists. The original
    # seeds are not the top scoring tokens, so incorrect terminal dots fail.
    h=WinningTerminalHead([0,1,8,20],[0,0,0,0])
    x=torch.ones((4,h.d),device='cuda',dtype=torch.float16)
    x[2].neg_()
    packet,path=run_path(h,0,rescue_cap=32,x=x,graph=graph)
    z=h.native_linear(x,h.w).masked_fill(~h.candidates_dynamic(x)['mask'],-torch.inf)
    v,i=z.topk(4,dim=1)
    assert torch.equal(packet[:,1:]>>16,i)
    assert torch.equal((packet[:,1:]&65535).to(torch.int16).view(torch.float16),v)
    assert packet[:,0].tolist()==[2]*4
    assert path.packed_count.item()==-1
    # Counters may include eager warm-up/capture work.
    if not graph:assert path.stats[3:5].tolist()==[3,1]


def test_dense_prefix_and_combined_decision():
    from lighthead.integration.tensor_parallel.query_optimized import _plan_dense_scan
    from lighthead.integration.tensor_parallel.sync_kernels import decision,query_counts,query_decision,query_sampler_plan,select_route
    m=5;w=4;packet=torch.zeros((m,w+1),device='cuda',dtype=torch.int64)
    packet[:,0]=torch.tensor([1,0,2,0,4],device='cuda')
    rows=torch.empty(m,device='cuda',dtype=torch.int64)
    count=torch.empty(1,device='cuda',dtype=torch.int32)
    flags=torch.empty(4,device='cuda',dtype=torch.bool)
    force=torch.zeros((),device='cuda',dtype=torch.bool)
    _plan_dense_scan[(1,)](packet,force,rows,count,flags,m,w,8,(1,2,4,5),num_warps=1)
    assert rows.tolist()==[1,3,0,2,4]
    assert count.item()==2 and flags.tolist()==[False,True,False,False]
    head=torch.ones((),device='cuda',dtype=torch.bool)
    good=torch.tensor([True,False,True,False,True],device='cuda')
    reason=torch.tensor([0,1,0,1,0],device='cuda',dtype=torch.int32)
    retry=torch.empty_like(good);flag=torch.empty_like(head)
    route=torch.empty((),device='cuda',dtype=torch.int32);old=torch.empty_like(route)
    query_sampler_plan(head,good,reason,retry,flag,route)
    select_route[(1,)](head,good|(reason==1),reason,old,m,8,num_warps=1)
    assert retry.tolist()==[False,True,False,True,False]
    assert flag.item() and route.item()==old.item()==0
    kind=torch.tensor([1,2,2,3,2],device='cuda',dtype=torch.int32)
    union=torch.full((1,),-1,device='cuda',dtype=torch.int32)
    out=torch.empty(8,device='cuda',dtype=torch.int32);base=torch.empty_like(out)
    decision(head,route,old,union,base);query_counts(kind,retry,base)
    query_decision(head,route,old,union,kind,retry,out)
    assert out.tolist()==base.tolist()==[1,0,0,-1,1,3,1,2]


def test_force_masks_only_screen_rows_on_graph_replay():
    from lighthead.integration.tensor_parallel.query_optimized import _effective_screen_rows
    force=torch.zeros((),device='cuda',dtype=torch.bool)
    actual=torch.tensor(3,device='cuda',dtype=torch.int32)
    screen=torch.empty_like(actual)
    full=torch.empty_like(actual)
    def execute():
        _effective_screen_rows[(1,)](force,screen,4,actual,num_warps=1)
        _effective_screen_rows[(1,)](force,full,4,None,num_warps=1)
    side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):execute()
    torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):execute()
    for forced,real in ((False,3),(True,3),(True,4),(False,2),(False,4)):
        force.fill_(forced);actual.fill_(real);g.replay()
        assert screen.item()==(0 if forced else real)
        assert full.item()==(0 if forced else 4)
        assert actual.item()==real  # collective wire metadata is immutable
