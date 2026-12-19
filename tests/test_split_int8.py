"""CPU bit packing and GPU eager/graph containment smoke tests."""
import pytest
import torch
from lighthead.core.metadata.split_int8 import pack_low, unpack_low, quantize_split

@pytest.mark.parametrize('high_bits',range(3,8))
def test_digits(high_bits):
    low_bits=8-high_bits
    factor=1<<low_bits
    source=torch.arange(-128,128,dtype=torch.int32).reshape(1,256)
    high=source>>low_bits
    low=source&(factor-1)
    packed=pack_low(low,low_bits)
    assert packed.numel()==source.numel()*low_bits//8
    assert torch.equal(unpack_low(packed,low_bits),low)
    assert torch.equal(high*factor+unpack_low(packed,low_bits),source)
    assert int(high.min())==-(1<<(high_bits-1))
    assert int(high.max())==(1<<(high_bits-1))-1
    w=torch.linspace(-1,1,256).reshape(1,-1).half()
    hi,lo,sc=quantize_split(w,128,high_bits)
    step=sc.double().repeat_interleave(128,dim=1)/factor
    code=hi*factor+lo
    assert int(code.min())>=-128 and int(code.max())<=127
    base=hi.double()*step*factor
    corr=(lo.double()-factor//2)*step
    exact=(code.double()-factor//2)*step
    assert torch.equal(base+corr,exact)
    assert bool(((exact-w.double()).abs()<=step).all())
    z=torch.zeros_like(w)
    zh,zl,zs=quantize_split(z,128,high_bits)
    assert not bool(zh.any()) and bool((zl==factor//2).all())
    assert bool((zs>0).all())

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA/Humming test')
@pytest.mark.parametrize('high_bits',[4,5,6])
@pytest.mark.parametrize('m',[1,2])
@torch.inference_mode()
def test_cuda_graph_containment(high_bits,m):
    import torch.nn.functional as F
    from lighthead.native.lt_backend.head import NativeRescoreHead
    from lighthead.bounds.directed.audit import audit_list, audit_stages
    from types import SimpleNamespace
    device='cuda'
    gen=torch.Generator(device=device).manual_seed(51)
    w=(torch.randn((4096,256),device=device,generator=gen)*.025).half()
    asset={'stats':{'original':{'norm':torch.ones(256)}}}
    head=NativeRescoreHead(w,asset,f'split_int8_high{high_bits}')
    # This smoke tests containment, NOT cuBLASLt descriptor qualification.
    head.bind_native(SimpleNamespace(m=m,linear=F.linear))
    x=torch.randn((m,256),device=device,generator=gen).half()
    def check(st):
        ref=F.linear(x,w)
        assert bool(st['ok'].item())
        assert len(st['stages'])==2
        assert audit_list(st)==0
        assert bool((st['terminal']<=st['initial']).all())
        for k,v in audit_stages(st,ref,20).items():
            if not k.endswith('_count_sum'):
                assert v==0,(k,v)
        required=ref>=ref.topk(20,dim=1).values[:,-1:]
        assert not bool((required&~st['mask']).any())
    # Match both candidate APIs used by diagnostic and dynamic serving.
    for run in (head.candidates,head.candidates_dynamic):
        f=lambda:run(x,m*32,32,snapshots=True)
        check(f())
        # Warm on same side stream before capture, as with the production graph.
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            f()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            st=f()
        for scale in (.01,1.,2.):
            x.copy_((torch.randn(x.shape,device=device,generator=gen)*scale).half())
            g.replay()
            check(st)
