"""GPU test: outward seed intervals and threshold contain stock F.linear."""
import unittest
try:
    import torch
except ImportError:torch=None

@unittest.skipUnless(torch is not None and torch.cuda.is_available(),"CUDA required")
class TestSeedBounds(unittest.TestCase):
    def test_stock(self):
        from .seed_rescore import directed_seed_bounds
        from lighthead.bounds.directed.head import norm
        import torch.nn.functional as F
        for dtype in (torch.float16,torch.bfloat16):
            with self.subTest(dtype=dtype):
                device='cuda';m,n,d,s=8,32,256,8
                # Exactly representable small integers, within the guarded BF16
                # domain; use a conservative FP32 accumulation allowance.
                x=torch.randint(-3,4,(m,d),device=device).to(dtype)
                w=torch.randint(-3,4,(n,d),device=device).to(dtype)
                seed=torch.stack([torch.randperm(n,device=device)[:s] for _ in range(m)])
                sv=torch.empty((m,s),device=device);sl=torch.empty_like(sv);su=torch.empty_like(sv)
                t=torch.empty(m,device=device);sm=torch.zeros((m,n),device=device,dtype=torch.bool)
                bad=torch.zeros(m,device=device,dtype=torch.int32)
                directed_seed_bounds(x,w,seed,norm(x),norm(w),sv,sl,su,t,sm,bad,3,0.001,rowwise=True)
                stock=F.linear(x,w).float().gather(1,seed)
                self.assertTrue(bool((bad==0).all()))
                self.assertTrue(bool(((sl<=stock)&(stock<=su)).all()))
                self.assertTrue(bool((t<=stock.topk(3,dim=1).values[:,2]).all()))
                self.assertTrue(bool(torch.isnan(sv).all()))
                self.assertTrue(bool(sm.gather(1,seed).all()))
if __name__=='__main__':unittest.main()
