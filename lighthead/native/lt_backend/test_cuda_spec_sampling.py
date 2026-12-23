"""Check the stochastic target support contract on the installed vLLM GPU stack."""
import unittest
from types import SimpleNamespace
try:
    import torch
    CUDA=torch.cuda.is_available()
except ImportError:
    CUDA=False


@unittest.skipUnless(CUDA,'CUDA required')
class SpecSamplingGPU(unittest.TestCase):
    def test_candidate_certificate_and_native_filter(self):
        from .spec_sampling import init_sampling,certify_support,validate_sampling_projection,stage_sampling
        m,n,c=2,128,8
        dev='cuda'
        x=torch.empty((m,256),device=dev,dtype=torch.float16)
        p=SimpleNamespace(m=m,n=n,active_caps=[c],force=torch.zeros((),device=dev,dtype=torch.bool))
        init_sampling(p,x,2)
        # Explicit request-state mapping, including a repeated request's verification row.
        mapping=torch.tensor([1,1],device=dev,dtype=torch.int32)
        stage_sampling(p,m,mapping,torch.tensor([1,2],device=dev,dtype=torch.int32),
            torch.tensor([.8,.95],device=dev),torch.tensor([.7,.6],device=dev))
        self.assertEqual(p.spec_k.tolist(),[2,2])
        keys=torch.full((m,c),n,device=dev,dtype=torch.int32)
        vals=torch.full((m,c),-torch.inf,device=dev,dtype=torch.float16)
        keys[:,:2]=torch.tensor([[3,7],[2,6]],device=dev,dtype=torch.int32)
        vals[:,:2]=torch.tensor([[8.,1.],[8.,1.]],device=dev,dtype=torch.float16)
        bad=torch.zeros(1,device=dev,dtype=torch.int32)
        certify_support(p,keys,vals,bad,c)
        self.assertEqual(int(bad.item()),0)
        stock=torch.full((m,n),-4.,device=dev,dtype=torch.float16)
        stock.scatter_(1,keys[:,:2].long(),vals[:,:2])
        sparse=torch.full_like(stock,-torch.inf)
        sparse.scatter_(1,keys[:,:2].long(),vals[:,:2])
        self.assertTrue(validate_sampling_projection(stock,sparse,2))
        # Omitting the native kth token cannot pass.
        sparse[0,7]=-torch.inf
        self.assertFalse(validate_sampling_projection(stock,sparse,2))

if __name__=='__main__':unittest.main()
