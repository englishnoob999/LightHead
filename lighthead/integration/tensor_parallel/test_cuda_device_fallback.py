"""A separate conditional graph must preserve a good packet or fully repair it."""
import unittest
from types import SimpleNamespace
try:
    import torch
    import triton
    import vllm
    HAS_GPU=torch.cuda.is_available()
except ImportError:
    HAS_GPU=False


@unittest.skipUnless(HAS_GPU,'requires CUDA, Triton, vLLM')
class DeviceFallbackGPU(unittest.TestCase):
    def test_actual_m_and_uncertain_route(self):
        for dtype in (torch.float16,torch.bfloat16):
            for cap in (None,2.0):
                with self.subTest(dtype=dtype,softcap=cap):self._case(dtype,cap)

    def _case(self,dtype,cap):
        from .device_fallback import ReplicatedHead,DeviceFallback
        from lighthead.integration.vllm.softcap import Softcap16
        from vllm.v1.worker.gpu.sample.gumbel import apply_temperature,gumbel_sample
        from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
        gen=torch.Generator(device='cuda').manual_seed(42)
        q=8;m=5;d=256;n=1024
        weights=[torch.randn((n//2,d),device='cuda',dtype=dtype,generator=gen)*.1 for _ in range(2)]
        head=ReplicatedHead.__new__(ReplicatedHead)
        head.local=weights[0];head.peer=weights[1];head.weights=tuple(weights)
        head.softcap=Softcap16(cap,'cuda',dtype) if cap is not None else None
        head.raw=torch.empty((q,n),device='cuda',dtype=dtype) if cap is not None else None
        def stock(x):
            z=torch.cat([torch.nn.functional.linear(x,w) for w in weights],dim=1)
            return torch.tanh(z/cap)*cap if cap is not None else z
        path=SimpleNamespace(x=torch.randn((q,d),device='cuda',dtype=dtype,generator=gen)*.125)
        sampler=SimpleNamespace(mapping=torch.arange(q,device='cuda',dtype=torch.int32),
            token=torch.full((q,),-13,device='cuda',dtype=torch.int64),
            filtered=torch.empty((q,n),device='cuda',dtype=torch.float32),
            temperature=torch.full((q,),.6,device='cuda'),K=torch.full((q,),20,device='cuda',dtype=torch.int32),
            P=torch.full((q,),.95,device='cuda'),fp64=False,k=20,p=.95,temp=.6)
        c=SimpleNamespace(path=path,sampler=sampler,seeds=torch.arange(q,device='cuda',dtype=torch.int64),
            pos=torch.arange(q,device='cuda',dtype=torch.int64),readback=torch.zeros(8,device='cuda',dtype=torch.int32))
        x=path.x[:m].clone()
        ref=stock(x)
        verifier=DeviceFallback(head,c,m)
        self.assertIsNone(verifier.qualify(x,ref))
        self.assertTrue((sampler.token[m:]==-13).all().item())
        stable=sampler.token[:m].clone()
        c.readback[0:1].fill_(1);c.readback[1:2].zero_()
        verifier.replay()
        self.assertTrue(torch.equal(stable,sampler.token[:m]))
        # The previous Native results are not reused after a new request.
        x=path.x[:m].clone()*2
        self.assertIsNone(verifier.qualify(x,stock(x)))
        self.assertTrue((sampler.token[m:]==-13).all().item())
        # Dynamic, nonuniform request metadata and saturated softcap ties
        # must be repaired from the same actual-M native projection.
        x=path.x[:m].clone()*8
        c.path.x[:m].copy_(x)
        sampler.K[:m].copy_(torch.tensor([1,2,7,20,16],device='cuda',dtype=torch.int32))
        sampler.P[:m].copy_(torch.tensor([1.,.5,.95,.8,1.],device='cuda'))
        sampler.temperature[:m].copy_(torch.tensor([.2,.6,1.,2.,.9],device='cuda'))
        z=stock(x).float()
        apply_temperature(z,sampler.mapping[:m],sampler.temperature[:m])
        ref=apply_top_k_top_p(z,sampler.K[:m],sampler.P[:m])
        expected=gumbel_sample(ref,sampler.mapping[:m],sampler.temperature[:m],c.seeds[:m],c.pos[:m],
            apply_temperature=False,is_drafting=False,use_fp64=sampler.fp64).reshape(-1)
        c.readback[0:1].fill_(1);c.readback[1:2].fill_(4)
        verifier.replay()
        self.assertTrue(torch.equal(verifier.native_filtered,ref))
        self.assertTrue(torch.equal(sampler.token[:m],expected))
        self.assertTrue((sampler.token[m:]==-13).all().item())


if __name__=='__main__':unittest.main()
