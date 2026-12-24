"""Compare grouped directed seed bounds with original native_rows and stock."""
import unittest
from unittest.mock import patch
try:
    import torch
except ImportError:torch=None

@unittest.skipUnless(torch is not None and torch.cuda.is_available(),"CUDA required")
class TestGroupedSeed(unittest.TestCase):
    def test_grouped(self):
        from .seed_rescore import directed_seed_bounds
        from lighthead.bounds.directed.head import norm
        import torch.nn.functional as F
        device='cuda';m,n,d,s=16,128,256,33 # partial final tile
        x=torch.randint(-3,4,(m,d),device=device).half()
        w=torch.randint(-3,4,(n,d),device=device).half()
        seed=torch.stack([torch.randperm(n,device=device)[:s] for _ in range(m)])
        hn,wn=norm(x),norm(w)
        for dynamic in (False,True):
            runtime_k=torch.arange(m,device=device,dtype=torch.int32)%s+1 if dynamic else None
            for rowwise in (False,True):
                def run(tile,ids):
                    sv=torch.empty((m,s),device=device);sl=torch.empty_like(sv);su=torch.empty_like(sv)
                    t=torch.empty(m,device=device);sm=torch.zeros((m,n),device=device,dtype=torch.bool)
                    bad=torch.zeros(m if rowwise else 1,device=device,dtype=torch.int32)
                    with patch.dict('os.environ',{'LIGHTHEAD_DIRECTED_SEED_TILE':str(tile)}):
                        directed_seed_bounds(x,w,ids,hn,wn,sv,sl,su,t,sm,bad,3,0.001,
                                             runtime_k=runtime_k,rowwise=rowwise)
                    self.assertTrue(bool(torch.isnan(sv).all()))
                    return sl,su,t,sm,bad
                ref=run(1,seed)
                stock=F.linear(x,w).float().gather(1,seed)
                for tile in (2,4):
                    with self.subTest(tile=tile,rowwise=rowwise,dynamic=dynamic):
                        out=run(tile,seed)
                        for a,b in zip(out,ref):
                            self.assertTrue(torch.equal(a,b))
                        self.assertTrue(bool(((out[0]<=stock)&(stock<=out[1])).all()))
                        ks=runtime_k.long()-1 if runtime_k is not None else torch.full((m,),2,device=device,dtype=torch.long)
                        self.assertTrue(bool((out[2]<=stock.sort(descending=True).values.gather(1,ks[:,None]).flatten()).all()))
                        invalid=seed.clone();invalid[0,0]=-1
                        a,b=run(tile,invalid),run(1,invalid)
                        for z,y in zip(a,b):
                            self.assertTrue(torch.equal(z,y))
                        self.assertTrue(bool(a[-1].any()))
if __name__=='__main__':unittest.main()
