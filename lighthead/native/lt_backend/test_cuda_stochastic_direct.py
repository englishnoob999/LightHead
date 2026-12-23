"""Run on an actual CUDA host; no real cuBLASLt qualification is mocked."""
import unittest
from types import SimpleNamespace as NS
try:
    import torch
except ImportError:
    torch=None

@unittest.skipUnless(torch is not None and torch.cuda.is_available(),'CUDA required')
class DirectPacketTests(unittest.TestCase):
    def setUp(self):
        m,n,d=4,8,256
        self.m,self.n,self.d=m,n,d
        self.dev='cuda'
        self.w=torch.zeros((n,d),device=self.dev,dtype=torch.float16)
        self.w[:,0]=torch.tensor([1.,2.,3.,3.,5.,6.,7.,8.],device=self.dev)
        self.x=torch.zeros((m,d),device=self.dev,dtype=torch.float16)
        self.x[:,0]=torch.tensor([1.,-1.,1.,1.],device=self.dev)
        lo=torch.full((m,n),-10000.,device=self.dev)
        hi=torch.full_like(lo,10000.)
        terminal=torch.arange(1,n,device=self.dev,dtype=torch.int32).expand(m,-1)
        terminal=torch.cat([terminal,torch.full((m,1),-1,device=self.dev,dtype=torch.int32)],1)
        self.state=dict(hn=self.x.float().norm(dim=1),seed=torch.zeros((m,1),device=self.dev,dtype=torch.int64),
            seed_lower=lo[:,:1].contiguous(),seed_upper=hi[:,:1].contiguous(),
            terminal_ids=terminal,terminal=torch.full((m,),n-1,device=self.dev,dtype=torch.int32),
            counts=torch.full((m,),n,device=self.dev,dtype=torch.int32),
            mask=torch.ones((m,n),device=self.dev,dtype=torch.bool),lower=lo,upper=hi,
            bad=torch.zeros(m,device=self.dev,dtype=torch.int32))
        self.path=NS(x=self.x,head=NS(w=self.w,wn=self.w.float().norm(dim=1),acc=0.),
            m=m,n=n,d=d,seed_count=1,policy='qualified',
            enabled=torch.ones(1,device=self.dev,dtype=torch.bool),
            force=torch.zeros((),device=self.dev,dtype=torch.bool))
        self.keys=torch.empty((m,n),device=self.dev,dtype=torch.int32)
        self.raw=torch.empty((m,n),device=self.dev,dtype=torch.float16)
        self.bad=torch.empty(m,device=self.dev,dtype=torch.int32)

    def run_pack(self):
        from .stochastic_direct import direct_pack
        direct_pack(self.path,self.state,lambda p,b:b() if bool(p.item()) else None,
                    self.keys,self.raw,self.bad,self.n)

    def test_exact_rows_and_ties(self):
        self.run_pack()
        self.assertEqual(self.bad.tolist(),[0]*self.m)
        self.assertEqual(self.keys.tolist(),[list(range(self.n))]*self.m)
        torch.testing.assert_close(self.raw,torch.nn.functional.linear(self.x,self.w),rtol=0,atol=0)

    def test_exact_direct_native16_interval_input(self):
        self.run_pack()
        expected=(self.keys.clone(),self.raw.clone(),self.bad.clone())
        self.state['lower']=self.state['lower'].half()
        self.state['upper']=self.state['upper'].half()
        self.run_pack()
        for actual,ref in zip((self.keys,self.raw,self.bad),expected):
            self.assertTrue(torch.equal(actual,ref))

    def test_duplicate_overflow_bad_row_and_valid_neighbor(self):
        self.state['terminal_ids'][0,1]=self.state['terminal_ids'][0,0]
        self.state['terminal'][1]=self.n
        self.state['bad'][2]=1
        self.run_pack()
        self.assertEqual(self.bad.tolist(),[1,1,1,0])
        self.assertTrue(bool((self.keys[:3]==self.n).all()))
        self.assertTrue(bool(torch.isneginf(self.raw[:3]).all()))
        torch.testing.assert_close(self.raw[3:],torch.nn.functional.linear(self.x,self.w)[3:])

    def test_exact_topk_preserves_cutoff_ties_and_drops_uncertain_low(self):
        from .stochastic_direct import direct_pack
        # Inflate the norm bound of one low candidate. Other FP16 intervals
        # collapse; candidate zero is provably below the kth exact value.
        self.path.head.acc=1.e-5
        self.path.head.wn[0]=10000.
        self.path.spec_k=torch.full((self.m,),5,device=self.dev,dtype=torch.int32)
        emitted=torch.empty_like(self.bad)
        def run_topk():
            direct_pack(self.path,self.state,lambda p,b:b() if bool(p.item()) else None,
                self.keys,self.raw,self.bad,self.n,emitted_count=emitted)
        run_topk()
        self.assertEqual(self.bad[0].item(),0)
        self.assertEqual(emitted[0].item(),6) # k=5, two exact cutoff ties at 3
        self.assertEqual(self.keys[0].tolist(),[2,3,4,5,6,7,self.n,self.n])
        self.assertEqual(self.raw[0,:6].tolist(),[3.,3.,5.,6.,7.,8.])
        self.assertEqual(self.bad[1].item(),1) # -1 uncertain near top
        self.assertEqual(emitted[1].item(),0)
        # An uncertain candidate that may tie (or beat) cutoff is unresolved.
        self.path.head.wn[2]=10000.
        run_topk()
        self.assertEqual(self.bad[0].item(),1)
        self.assertEqual(emitted[0].item(),0)
        self.assertEqual(self.keys[0].tolist(),[self.n]*self.n)

    def test_qualified_direct_short_and_long_independent_rows(self):
        from .direct_rescore import direct_pack_qualified
        for n in (8,64):
            with self.subTest(n=n):
                w=torch.zeros((n,self.d),device=self.dev,dtype=torch.float16)
                w[:,0]=torch.arange(n,device=self.dev,dtype=torch.float16)
                stock=torch.nn.functional.linear(self.x,w)
                self.path.head.w=w
                self.path.head.n=n
                terminal=torch.arange(1,n,device=self.dev,dtype=torch.int32).expand(self.m,-1).contiguous()
                terminal=torch.cat((terminal,torch.full((self.m,1),-1,device=self.dev,dtype=torch.int32)),dim=1)
                state=dict(seed=self.state['seed'],seed_values=stock[:,:1].float().contiguous(),
                    terminal_ids=terminal,terminal=torch.full((self.m,),n-1,device=self.dev,dtype=torch.int32),
                    counts=torch.full((self.m,),n,device=self.dev,dtype=torch.int32),
                    mask=torch.ones((self.m,n),device=self.dev,dtype=torch.bool),bad=torch.zeros_like(self.bad))
                state['bad'][1]=1
                state['terminal'][2]=n # overflow isolated to row 2
                keys=torch.empty((self.m,n),device=self.dev,dtype=torch.int32)
                raw=torch.empty((self.m,n),device=self.dev,dtype=torch.float16)
                emitted=torch.empty_like(self.bad)
                direct_pack_qualified(self.path,state,lambda pred,body:body() if bool(pred.item()) else None,
                    keys,raw,self.bad,n,emitted_count=emitted)
                self.assertEqual(self.bad.tolist(),[0,1,1,0])
                self.assertEqual(keys[0].tolist(),list(range(n)))
                self.assertEqual(keys[3].tolist(),list(range(n)))
                torch.testing.assert_close(raw[[0,3]],stock[[0,3]],rtol=0,atol=0)
                self.assertTrue(bool((keys[1:3]==n).all()))
                self.assertTrue(bool(torch.isneginf(raw[1:3]).all()))

    def test_noncollapsed_interval_and_force_route(self):
        self.path.head.acc=.1
        self.run_pack()
        self.assertTrue(bool((self.bad==1).all()))
        self.path.head.acc=0.
        self.path.force.fill_(True)
        self.run_pack()
        self.assertTrue(bool((self.bad==1).all()))
        self.assertTrue(bool((self.keys==self.n).all()))

if __name__=='__main__':
    unittest.main()
