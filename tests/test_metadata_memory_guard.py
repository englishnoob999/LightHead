import pytest
from lighthead.core.metadata.memory import MetadataMemoryGuard,MIB,GIB


class FakeCuda:
    def __init__(self,allocated=21*GIB,reserved=22*GIB,external=GIB,total=48*GIB):
        self.allocated=allocated;self.reserved=reserved
        self.total=total;self.external=external;self.pinned=0
        self.syncs=0;self.empties=0
    def mem_get_info(self,device):
        return max(0,self.total-self.reserved-self.external),self.total
    def memory_allocated(self,device):return self.allocated
    def memory_reserved(self,device):return self.reserved
    def synchronize(self,device):self.syncs+=1
    def empty_cache(self):
        self.empties+=1
        # Simulate allocator releasing unused blocks while respecting live
        # allocations and non-releasable split blocks.
        self.reserved=self.allocated+self.pinned


def test_reclaim_before_device_exhaustion():
    cuda=FakeCuda()
    guard=MetadataMemoryGuard(0,cuda=cuda)
    assert cuda.empties==1
    assert cuda.reserved==cuda.allocated
    cuda.reserved+=256*MIB
    guard.checkpoint('base fit trial 1')
    assert cuda.empties==1
    cuda.reserved+=256*MIB
    guard.checkpoint('base fit trial 2')
    assert cuda.empties==2
    assert cuda.allocated==21*GIB
    assert guard.summary()['released_bytes']==(GIB+512*MIB)
    assert guard.summary()['sampled_peak_reserved_bytes']==22*GIB
    assert cuda.syncs==cuda.empties


def test_pressure_without_large_idle_cache():
    cuda=FakeCuda()
    g=MetadataMemoryGuard(0,cuda=cuda)
    cuda.external=26*GIB
    cuda.reserved+=64*MIB
    g.checkpoint('residual fit')
    assert cuda.empties==2
    assert g.summary()['final']['free_bytes']==GIB


def test_no_busy_reclaim_of_nonreleasable_blocks():
    cuda=FakeCuda()
    cuda.pinned=GIB
    guard=MetadataMemoryGuard(0,cuda=cuda)
    for _ in range(20):guard.checkpoint()
    assert cuda.empties==1
    cuda.reserved+=512*MIB
    guard.checkpoint()
    assert cuda.empties==2


def test_fail_cleanly_on_unrecoverable_pressure():
    cuda=FakeCuda()
    g=MetadataMemoryGuard(0,cuda=cuda)
    cuda.external=cuda.total-cuda.allocated-10*MIB
    with pytest.raises(RuntimeError,match='metadata memory exhausted during base fit'):
        g.checkpoint('base fit')
    assert cuda.empties==2


def test_guard_does_not_change_scale_search_bits():
    torch=pytest.importorskip('torch')
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from lighthead.quantization.base.quant import fit_quant
    from lighthead.quantization.objectives.quant import Objective,fit_base
    rng=torch.Generator(device='cpu').manual_seed(13)
    w=torch.randn((8,128),dtype=torch.float64,generator=rng).cuda()
    proxy=torch.linspace(.25,1.,128,device=w.device,dtype=torch.float64)
    obj=Objective(proxy,128,'weighted_l3')
    guard=MetadataMemoryGuard(w.device,max_idle_bytes=64*MIB)
    for fit in (
        lambda g:fit_quant(w,5,128,'l2',return_codes=True,memory_guard=g),
        lambda g:fit_base(w,5,128,obj,True,memory_guard=g),
    ):
        a=fit(None);b=fit(guard)
        assert torch.equal(a[0].view(torch.int64),b[0].view(torch.int64))
        assert torch.equal(a[1].view(torch.int16),b[1].view(torch.int16))
        assert torch.equal(a[2],b[2])
    guard.checkpoint('complete',force=True)
