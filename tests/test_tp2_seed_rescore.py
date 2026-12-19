"""GPU checks for the experimental TP2 seed projection and seed bounds."""
import pytest

torch=pytest.importorskip('torch')
tr=pytest.importorskip('triton')
if not torch.cuda.is_available():
    pytest.skip('CUDA required',allow_module_level=True)

from lighthead.native.lt_backend.seed_rescore import seed_rescore
from lighthead.core.metadata.kernels import seed_interval
from lighthead.bounds.directed.head import norm


def run_interval(x,w,seed,mode,k):
    m,d=x.shape;n=w.shape[0];s=seed.shape[1]
    values,layout,parts=seed_rescore(x,w,seed,mode)
    sv=torch.empty((m,s),device=x.device,dtype=torch.float32)
    sl=torch.empty_like(sv);su=torch.empty_like(sv)
    t=torch.empty(m,device=x.device,dtype=torch.float32)
    sm=torch.zeros((m,n),device=x.device,dtype=torch.bool)
    bad=torch.zeros(m,device=x.device,dtype=torch.int32)
    # Conservative upward FP32 gamma bound (same error budget as the
    # production seed interval; slightly inflated for test scalar rounding).
    nu=(2*d+2)*2**-24
    acc=nu/(1-nu)*1.000001
    seed_interval[(m,)](values,seed,norm(x),norm(w),sv,sl,su,t,sm,bad,
                         n,s,s,1,acc,tr.next_power_of_2(max(2,s)),
                         k,True,True,0,layout,parts,num_warps=4,enable_fp_fusion=False)
    return sv,sl,su,t,sm,bad


@pytest.mark.parametrize('mode',['rowwise','rowwise_splitk'])
@pytest.mark.parametrize('m,d,s',[(1,96,13),(1,4096,32),(4,3072,32),(16,1536,32),(64,4096,32)])
def test_seed_interval_contains_stock(mode,m,d,s):
    g=torch.Generator(device='cuda').manual_seed(1729)
    w=torch.randn((128,d),device='cuda',dtype=torch.float16,generator=g)
    x=torch.randn((m,d),device='cuda',dtype=torch.float16,generator=g)
    seed=torch.rand((m,w.shape[0]),device='cuda',generator=g).topk(s,dim=1).indices.contiguous()
    k=torch.arange(m,device='cuda',dtype=torch.int32)%s+1
    sv,sl,su,t,sm,bad=run_interval(x,w,seed,mode,k)
    stock=torch.nn.functional.linear(x,w).gather(1,seed).float()
    exact=(x.double()[:,None,:]*w[seed].double()).sum(-1).half().float()
    assert not bad.any().item()
    assert sm.sum(1).eq(s).all().item()
    assert sm.gather(1,seed).all().item()
    assert ((sl<=stock)&(stock<=su)).all().item()
    assert ((sl<=exact)&(exact<=su)).all().item()
    assert ((sl<=sv)&(sv<=su)).all().item()
    torch.testing.assert_close(sv,exact,rtol=.001,atol=.004)
    expected=sl.sort(1,descending=True).values.gather(1,(k-1).long()[:,None]).squeeze(1)
    torch.testing.assert_close(t,expected,rtol=0,atol=0)


@pytest.mark.parametrize('mode',['rowwise','rowwise_splitk'])
def test_invalid_seed_ids_are_row_local(mode):
    x=torch.ones((3,96),device='cuda',dtype=torch.float16)
    w=torch.ones((8,96),device='cuda',dtype=torch.float16)
    seed=torch.tensor([[0,1,2],[0,0,2],[0,-1,8]],device='cuda',dtype=torch.int64)
    k=torch.ones(3,device='cuda',dtype=torch.int32)
    sv,sl,su,t,sm,bad=run_interval(x,w,seed,mode,k)
    assert bad.tolist()==[0,1,1]
    assert sv[0].tolist()==[96.,96.,96.]
    assert sm.sum(1).tolist()==[3,0,0]
    assert torch.isinf(t[1:]).all().item()


@pytest.mark.parametrize('mode',['rowwise','rowwise_splitk'])
def test_seed_cuda_graph(mode):
    x=torch.ones((4,1536),device='cuda',dtype=torch.float16)
    w=torch.ones((16,1536),device='cuda',dtype=torch.float16)
    seed=torch.arange(8,device='cuda',dtype=torch.int64).expand(4,8).contiguous()
    k=torch.full((4,),4,device='cuda',dtype=torch.int32)
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):run_interval(x,w,seed,mode,k)
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sv,sl,su,t,sm,bad=run_interval(x,w,seed,mode,k)
    x.fill_(2)
    graph.replay()
    assert sv.eq(3072).all().item()
    assert not bad.any().item()
