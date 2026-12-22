"""Real K is unchanged; only ordinary progressive Humming is zero-extended."""
import importlib.util
import unittest
from lighthead.core.metadata.coarse_padding import padded_hidden_size,pad_coarse_input,pad_coarse_payload
from lighthead.bounds.directed.mathbound import acc_bound
from lighthead.integration.vllm.contract import validate_config
from lighthead.integration.tensor_parallel.contract import geometry

try:
    import torch
except ImportError:
    torch=None


class Geometry(unittest.TestCase):
    def test_performance_geometry(self):
        config=dict(model_type='nemotron_h',hidden_size=2688,vocab_size=131072)
        self.assertEqual(validate_config(config,performance=True),(131072,2688))
        self.assertEqual(geometry(config,performance=True),(131072,2688,65536))
        self.assertEqual(padded_hidden_size(2688),2816)
        self.assertEqual(padded_hidden_size(4096),4096)
        self.assertGreaterEqual(acc_bound(2816),acc_bound(2688))
        # Strict/legacy/spec paths retain their old geometry contract.
        with self.assertRaises(ValueError):
            validate_config(dict(config,model_type='qwen3'))
        for d in (0,128,2689,2704):
            with self.subTest(d=d),self.assertRaises(ValueError):
                validate_config(dict(config,hidden_size=d),performance=True)


@unittest.skipIf(torch is None,'PyTorch required')
class CoarsePayload(unittest.TestCase):
    def test_real_payload_preserved_and_padding_is_zero(self):
        d=2688;k=padded_hidden_size(d);g=128
        for dtype in (torch.float16,torch.bfloat16):
            for bits in (5,6,7):
                with self.subTest(dtype=dtype,bits=bits):
                    rnd=torch.Generator().manual_seed(27)
                    c=torch.randint(-(1<<(bits-1)),1<<(bits-1),(3,d),generator=rnd,dtype=torch.int32)
                    s=torch.full((3,d//g),2**-5,dtype=dtype)
                    cp,sp=pad_coarse_payload(c,s,k,g)
                    self.assertEqual(cp.shape,(3,k))
                    self.assertEqual(sp.shape,(3,k//g))
                    self.assertTrue(torch.equal(c,cp[:,:d]))
                    self.assertTrue(torch.equal(s,sp[:,:d//g]))
                    self.assertTrue(bool((cp[:,d:]==0).all()))
                    self.assertTrue(bool((sp[:,d//g:]==1).all()))
                    self.assertTrue(bool(((cp+(1<<(bits-1)))[:,d:]==1<<(bits-1)).all()))
                    ref=c.double()*s.double().repeat_interleave(g,dim=1)
                    actual=cp.double()*sp.double().repeat_interleave(g,dim=1)
                    h=torch.randint(-16,16,(4,d),generator=rnd).to(dtype)/16
                    hp=pad_coarse_input(h,k)
                    self.assertTrue(torch.equal(ref,actual[:,:d]))
                    self.assertTrue(torch.equal(h,hp[:,:d]))
                    self.assertTrue(bool((hp[:,d:]==0).all()))
                    self.assertTrue(torch.equal(h.double()@ref.T,hp.double()@actual.T))

    def test_aligned_path_no_allocation(self):
        c=torch.zeros(2,4096,dtype=torch.int32)
        s=torch.ones(2,32,dtype=torch.float16)
        self.assertIs(pad_coarse_input(c,4096),c)
        cp,sp=pad_coarse_payload(c,s,4096,128)
        self.assertIs(cp,c);self.assertIs(sp,s)
        with self.assertRaises(ValueError):
            pad_coarse_input(c,2048)
        with self.assertRaises(ValueError):
            pad_coarse_payload(c,s,4097,128)


@unittest.skipUnless(torch is not None and importlib.util.find_spec('triton'),
                     'PyTorch and Triton imports required')
class MetadataCPU(unittest.TestCase):
    def test_actual_fitter_and_residual_geometry_with_mock_humming(self):
        """Exercise production metadata construction with CPU quantization.

        This deliberately stands in for only the Humming packing/transform
        implementation and the CUDA directed norm, not the residual fitter.
        """
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        from lighthead.core.metadata import metadata
        from lighthead.core.metadata.head import ProgressiveResidualHead

        class MockLayer:
            def __init__(self,shape_n,shape_k,weight_config,torch_dtype):
                self.g=weight_config['group_size']
                bits=int(weight_config['dtype'][3:])
                self.weight_schema=SimpleNamespace(b_dtype=SimpleNamespace(num_bits=bits))
                self.weight=torch.empty(shape_n,shape_k,dtype=torch.int32)
                self.weight_scale=torch.empty(shape_n,shape_k//self.g,dtype=torch_dtype)
            def to(self,device):return self
            def transform(self):pass
            def __call__(self,x):
                q=decode(self.weight,self.weight_scale,None,None,self.weight_schema.b_dtype,packed=True)
                return (x.double()@q.T).to(x.dtype)

        def decode(c,s,_a,_b,dtype,packed):
            return (c.double()-(1<<(dtype.num_bits-1)))*s.double().repeat_interleave(128,dim=1)

        mods={
            'humming':SimpleNamespace(ops=SimpleNamespace(pack_weight=lambda c,b:c.clone(),
                                                          unpack_weight=lambda c,b,dtype=None:c.clone())),
            'humming.layer':SimpleNamespace(HummingLayer=MockLayer),
            'humming.utils':SimpleNamespace(),
            'humming.utils.weight':SimpleNamespace(dequantize_weight=decode),
        }
        d=2688
        for dtype in (torch.float16,torch.bfloat16):
            with self.subTest(dtype=dtype),patch.dict(sys.modules,mods),patch.object(metadata,'norm',lambda z:torch.linalg.vector_norm(z.double(),dim=-1).float()):
                gen=torch.Generator().manual_seed(5)
                w=(torch.randn(3,d,generator=gen)*.025).to(dtype)
                gamma=torch.rand(d,generator=gen)+.1
                asset={'diags':{'original':torch.ones(d)},'stats':{'original':{'norm':gamma}}}
                head=ProgressiveResidualHead(w,asset,'progressive_int5',grid=2,iters=0,ctas=8)
                layer=head.layers[0]
                self.assertEqual((head.d,head.coarse_d),(d,2816))
                self.assertIs(head.w,w)
                self.assertEqual(head.acc,acc_bound(2816))
                self.assertEqual(layer.weight.shape,(3,2816))
                self.assertTrue(bool((layer.weight[:,d:]==16).all()))
                self.assertTrue(bool((layer.weight_scale[:,d//128:]==1).all()))
                self.assertEqual(head.group_ids.max().item(),d)
                self.assertEqual(head.geom.ids.numel(),d)
                self.assertEqual(head.r0.shape,(3,head.ng))
                for packed,scale,_,_,_,_ in head.planes:
                    self.assertEqual(packed.shape,(3,d//8))
                    self.assertEqual(scale.shape,(3,d//128))
                x=(torch.randn(2,d,generator=gen)*.125).to(dtype)
                hp=x.index_select(1,head.perm)
                q=decode(layer.weight,layer.weight_scale,None,None,layer.weight_schema.b_dtype,True)
                expected=(hp.double()@q[:,:d].T).to(dtype)
                self.assertTrue(torch.equal(head.project_coarse(hp),expected))

@unittest.skipUnless(torch is not None and torch.cuda.is_available()
                     and importlib.util.find_spec('humming') and importlib.util.find_spec('triton'),
                     'CUDA, Humming and Triton required')
class ProgressiveGPU(unittest.TestCase):
    def test_original_head_and_containment(self):
        import torch.nn.functional as F
        from types import SimpleNamespace
        from lighthead.native.lt_backend.head import NativeRescoreHead
        from lighthead.bounds.directed.audit import audit_list,audit_stages
        d=2688;n=256;m=2
        for dtype in (torch.float16,torch.bfloat16):
            with self.subTest(dtype=dtype),torch.inference_mode():
                gen=torch.Generator(device='cuda').manual_seed(51)
                w=(torch.randn((n,d),device='cuda',generator=gen)*.025).to(dtype)
                asset={'diags':{'original':torch.ones(d)},'stats':{'original':{'norm':torch.ones(d)}}}
                head=NativeRescoreHead(w,asset,'progressive_int5',grid=2,iters=0,ctas=8)
                self.assertEqual((head.d,head.coarse_d),(d,2816))
                self.assertEqual(head.w.data_ptr(),w.data_ptr())
                self.assertEqual(head.perm.numel(),d)
                self.assertEqual(head.planes[0][0].shape[-1],d//8)
                self.assertEqual(head.planes[0][1].shape[-1],d//128)
                # Synthetic containment check, not production cuBLASLt qualification.
                head.bind_native(SimpleNamespace(m=m,linear=F.linear))
                x=(torch.randn((m,d),device='cuda',generator=gen)*.125).to(dtype)
                def check(st):
                    ref=F.linear(x,w)
                    self.assertTrue(bool(st['ok'].all()))
                    self.assertEqual(audit_list(st),0)
                    for name,value in audit_stages(st,ref,20).items():
                        if not name.endswith('_count_sum'):
                            self.assertEqual(value,0,(dtype,name,value))
                    required=ref>=ref.topk(20,dim=1).values[:,-1:]
                    self.assertFalse(bool((required&~st['mask']).any()))
                self.assertEqual(head.approximate(x).shape,(m,n))
                for run in (head.candidates,head.candidates_dynamic):
                    f=lambda:run(x,m*32,32,snapshots=True)
                    check(f())
                    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):f()
                    torch.cuda.current_stream().wait_stream(stream)
                    torch.cuda.synchronize()
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):st=f()
                    for scale in (.01,.125,1.):
                        x.copy_((torch.randn(x.shape,device='cuda',generator=gen)*scale).to(dtype))
                        graph.replay();check(st)
                    del graph,st


if __name__=='__main__':
    unittest.main()
