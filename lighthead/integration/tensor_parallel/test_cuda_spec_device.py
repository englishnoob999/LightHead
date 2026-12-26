"""Regression of actual-M speculative recovery including shared graph pool."""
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
class SpecDeviceGPU(unittest.TestCase):
    def test_full_packet_and_noop_interleaved_actual_m(self):
        self._full_packet(torch.float16)

    def test_bf16_full_packet_and_noop_interleaved_actual_m(self):
        self._full_packet(torch.bfloat16)

    def _full_packet(self,dtype):
        from .device_fallback import ReplicatedHead
        from .speculative_device import SpecDeviceFallback,SpecBucketSampler
        from .speculative_compact import PacketVerifier
        dev=torch.device('cuda');q=8;n=1024;d=256;k=20
        gen=torch.Generator(device=dev).manual_seed(413)
        w=[torch.randn((n//2,d),device=dev,dtype=dtype,generator=gen)*.1 for _ in range(2)]
        head=ReplicatedHead.__new__(ReplicatedHead)
        head.local=w[0];head.peer=w[1];head.weights=tuple(w)
        path=SimpleNamespace(x=torch.randn((q,d),device=dev,dtype=dtype,generator=gen))
        verifier=PacketVerifier(q,n,n//2,2,k,64,dev,False,dtype=dtype)
        raw=torch.empty((q,n),device=dev,dtype=dtype)
        stats=torch.zeros(6,device=dev,dtype=torch.int64)
        filtered=torch.empty((q,n),device=dev,dtype=torch.float32)
        bucket=SpecBucketSampler(verifier,raw,filtered,torch.cuda.graph_pool_handle())
        pool=torch.cuda.graph_pool_handle()
        graph={m:SpecDeviceFallback(head,path,verifier,m,raw,stats,bucket,pool) for m in (3,5)}
        self.assertIs(graph[3].bucket,graph[5].bucket)
        stats.zero_()
        # Exercise non-capture replay order and changing input on each replay.
        for m in (5,3,5,3):
            verifier.spec_token.fill_(-13)
            verifier.spec_accept.zero_()
            x=torch.randn((m,d),device=dev,dtype=dtype,generator=gen)
            self.assertIsNone(graph[m].qualify(x,head.project(x)))
            self.assertIsNone(graph[m].qualify_sampler_ties())
            self.assertTrue(bool((verifier.spec_token[m:]==-13).all().item()))
        self.assertEqual(stats.tolist(),[12,48,16,0,16,16])


if __name__=='__main__':unittest.main()
