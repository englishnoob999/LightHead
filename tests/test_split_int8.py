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

def test_direct_int8_quantization():
    w=torch.linspace(-1,1,256).reshape(1,-1).half()
    hi,lo,sc=quantize_split(w,128,8)
    step=sc.double().repeat_interleave(128,dim=1)
    assert not bool(lo.any())
    assert -128<=int(hi.min())<=int(hi.max())<=127
    assert bool(((hi.double()*step-w.double()).abs()<=step).all())
    zh,zl,zs=quantize_split(torch.zeros_like(w),128,8)
    assert not bool(zh.any()) and not bool(zl.any()) and bool((zs>0).all())

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA/Humming test')
@pytest.mark.parametrize('high_bits,mode',[(b,mode) for b in (4,5,6,7) for mode in ('split','fused','persistent')]+[(8,'split')])
@pytest.mark.parametrize('m',[1,2])
@torch.inference_mode()
def test_cuda_graph_containment(high_bits,m,mode):
    import torch.nn.functional as F
    from lighthead.native.lt_backend.head import NativeRescoreHead
    from lighthead.bounds.directed.audit import audit_list, audit_stages
    from types import SimpleNamespace
    device='cuda'
    gen=torch.Generator(device=device).manual_seed(51)
    w=(torch.randn((4096,256),device=device,generator=gen)*.025).half()
    asset={'stats':{'original':{'norm':torch.ones(256)}}}
    from lighthead.core.metadata.split_variant import variant_name
    head=NativeRescoreHead(w,asset,variant_name(high_bits,mode,32),ctas=8)
    # This smoke tests containment, NOT cuBLASLt descriptor qualification.
    head.bind_native(SimpleNamespace(m=m,linear=F.linear))
    x=torch.randn((m,256),device=device,generator=gen).half()
    def check(st,k=20):
        ref=F.linear(x,w)
        assert bool(st['ok'].item())
        assert len(st['stages'])==(1 if high_bits==8 else 2)
        if high_bits==8:
            assert head.planes==[] and not head.plane_bytes
            assert torch.equal(st['initial'],st['terminal'])
        assert audit_list(st)==0
        assert bool((st['terminal']<=st['initial']).all())
        for name,v in audit_stages(st,ref,k).items():
            if not name.endswith('_count_sum'):
                assert v==0,(name,v)
        required=ref>=ref.topk(k,dim=1).values[:,-1:]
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

    # Zero input forces vocabulary-wide ties. No truncation is allowed.
    x.zero_()
    st=head.candidates(x,m*32,32,snapshots=True)
    check(st)
    assert bool(st['mask'].all()) and bool((st['terminal']==w.shape[0]-32).all())
    # Exercise the pruned-bounds route used by greedy verification.
    x.copy_(torch.randn(x.shape,device=device,generator=gen).half())
    st=head.candidates_dynamic(x,m*32,32,rowwise=True,prune_bounds=True)
    assert bool(st['ok'].all()) and audit_list(st)==0
    ref=F.linear(x,w)
    assert not bool(((ref>=ref.topk(20,dim=1).values[:,-1:])&~st['mask']).any())

    if mode!='split' or high_bits==8:
        # Large runtime K must use full initial lower-bound cutoff. Capture
        # both flat paths if conditional CUDA graphs are available.
        from lighthead.integration.graph_runtime.conditional import capture_if
        k=torch.full((m,),20,device=device,dtype=torch.int32)
        eager=lambda pred,body:body() if bool(pred.item()) else None
        def dynamic(if_body):
            return head.candidates_dynamic(x,m*32,32,snapshots=True,
                runtime_k=k,max_k=64,if_body=if_body)
        for value in (20,40,20,64):
            k.fill_(value);check(dynamic(eager),value)
        g=torch.cuda.CUDAGraph()
        if hasattr(g,'begin_capture_to_if_node') and hasattr(g,'end_capture_to_conditional_node'):
            side=torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):dynamic(lambda pred,body:body())
            torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
            with torch.cuda.graph(g):
                st=dynamic(lambda pred,body:capture_if(g,pred,body))
            for value in (20,40,20,64):
                k.fill_(value);g.replay();check(st,value)
