"""CUDA graph smoke with a minimal candidate backend (real backend tested live)."""
import unittest
from types import SimpleNamespace
try:
    import torch
except ImportError:torch=None

@unittest.skipUnless(torch is not None and torch.cuda.is_available(),"CUDA required")
class TestCudaComparison(unittest.TestCase):
    def test_same_input(self):
        from .seed_comparison import SeedComparison,SEEDS
        class Head:
            def __init__(self):
                self.n=128;self.sample_k=20;self.w=torch.zeros((128,256),device='cuda',dtype=torch.float16)
                self.perm=torch.arange(256,device='cuda')
                self.shared_workspace=None
            def project_coarse(self,x):return x[:,:128]
            def candidates(self,x,capacity,seed,**opts):
                self.assert_geometry=capacity==x.shape[0]*seed and opts['seed_mode']=='directed'
                for i in range(3):opts['head_events'][i].record()
                initial=(x[:,0]+seed).to(torch.int32)
                terminal=(x[:,0]+seed//2).to(torch.int32)
                counts=terminal+seed
                bad=torch.zeros(1,device=x.device,dtype=torch.int32)
                for i in range(3,6):opts['head_events'][i].record()
                return dict(initial=initial,terminal=terminal,counts=counts,bad=bad)
        head=Head();x=torch.ones((4,256),device='cuda',dtype=torch.float16)
        path=SimpleNamespace(m=4,x=x,head=head,active_m=torch.full((),3,device='cuda',dtype=torch.int32),
                             dynamic=False,prune_bounds=False)
        p=SeedComparison(every=1,repeats=1,limit=2,min_m=2)
        p.observe(path,3)
        self.assertIsNone(head.shared_workspace)
        s=p.summary()['shapes'][0]
        for seed in SEEDS:
            self.assertEqual(s['seeds'][str(seed)]['initial_with_seed'],2*seed+1)
        x.fill_(2)
        p.observe(path,3)
        self.assertEqual(p.summary()['shapes'][0]['samples'],2)
        self.assertTrue(head.assert_geometry)
if __name__=='__main__':unittest.main()
