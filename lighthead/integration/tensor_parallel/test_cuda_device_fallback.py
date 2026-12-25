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
        from .device_fallback import ReplicatedHead,DeviceFallback
        gen=torch.Generator(device='cuda').manual_seed(42)
        q=8;m=5;d=256;n=1024
        weights=[torch.randn((n//2,d),device='cuda',dtype=torch.float16,generator=gen)*.1 for _ in range(2)]
        head=ReplicatedHead.__new__(ReplicatedHead)
        head.local=weights[0];head.peer=weights[1];head.weights=tuple(weights)
        path=SimpleNamespace(x=torch.randn((q,d),device='cuda',dtype=torch.float16,generator=gen)*.125)
        sampler=SimpleNamespace(mapping=torch.arange(q,device='cuda',dtype=torch.int32),
            token=torch.full((q,),-13,device='cuda',dtype=torch.int64),
            filtered=torch.empty((q,n),device='cuda',dtype=torch.float32),
            temperature=torch.full((q,),.6,device='cuda'),K=torch.full((q,),20,device='cuda',dtype=torch.int32),
            P=torch.full((q,),.95,device='cuda'),fp64=False,k=20,p=.95,temp=.6)
        c=SimpleNamespace(path=path,sampler=sampler,seeds=torch.arange(q,device='cuda',dtype=torch.int64),
            pos=torch.arange(q,device='cuda',dtype=torch.int64),readback=torch.zeros(8,device='cuda',dtype=torch.int32))
        x=path.x[:m].clone()
        ref=head.project(x)
        verifier=DeviceFallback(head,c,m)
        self.assertIsNone(verifier.qualify(x,ref))
        self.assertTrue((sampler.token[m:]==-13).all().item())
        stable=sampler.token[:m].clone()
        c.readback[0:1].fill_(1);c.readback[1:2].zero_()
        verifier.replay()
        self.assertTrue(torch.equal(stable,sampler.token[:m]))
        # The previous Native results are not reused after a new request.
        x=path.x[:m].clone()*2
        self.assertIsNone(verifier.qualify(x,head.project(x)))
        self.assertTrue((sampler.token[m:]==-13).all().item())


if __name__=='__main__':unittest.main()
