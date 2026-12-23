"""Sparse terminal reconstruction equivalence and fail-closed tests."""
import unittest
try:
    import torch
    CUDA=torch.cuda.is_available()
except ImportError:
    CUDA=False


@unittest.skipUnless(CUDA,'CUDA required')
class SparseMaskGPU(unittest.TestCase):
    def setUp(self):
        self.m,self.n,self.s=3,512,2
        m,n=self.m,self.n
        self.dev='cuda'
        self.lo=torch.full((m,n),-2.,device=self.dev,dtype=torch.float16)
        self.hi=torch.linspace(-1.,1.,n,device=self.dev,dtype=torch.float16).repeat(m,1)
        self.sm=torch.zeros((m,n),device=self.dev,dtype=torch.bool)
        self.sm[:,0]=True;self.sm[:,1]=True
        self.t=torch.tensor([0.,-.25,.25],device=self.dev)
        self.ids=torch.full((m,n),-1,device=self.dev,dtype=torch.int32)
        self.ct=torch.zeros(m,device=self.dev,dtype=torch.int32)
        for row in range(m):
            good=torch.where((self.hi[row].float()>=self.t[row])&~self.sm[row])[0]
            self.ids[row,:len(good)]=good.int()
            self.ct[row]=len(good)

    def compare(self,actual=None,rowwise=True):
        from lighthead.bounds.screening.kernels import validate_mask
        from lighthead.bounds.screening.sparse_mask import sparse_validate_mask
        m,n=self.m,self.n
        scan=torch.zeros_like(self.sm)
        counts=torch.zeros_like(self.ct)
        bad=torch.zeros(m if rowwise else 1,device=self.dev,dtype=torch.int32)
        validate_mask[(4,m)](self.lo,self.hi,self.sm,self.t,scan,counts,bad,n,128,rowwise,ActualM=actual,num_warps=4)
        sparse=self.sm.clone()
        old_bad=bad.clone()
        new_bad=torch.zeros_like(bad)
        compact_counts=sparse_validate_mask(self.lo,self.hi,self.sm,self.t,sparse,
            self.ids,self.ct,new_bad,self.s,rowwise=rowwise,actual_m=actual)
        real=m if actual is None else int(actual.item())
        self.assertTrue(torch.equal(scan[:real],sparse[:real]))
        self.assertTrue(torch.equal(counts,compact_counts))
        self.assertTrue(torch.equal(old_bad,new_bad))

    def test_cutoff_ties_and_padding(self):
        self.hi[0,2]=self.t[0]
        self.ids[0,self.ct[0]]=2
        self.ct[0]+=1
        self.compare()
        self.compare(torch.tensor(2,device=self.dev,dtype=torch.int32),False)

    def test_dynamic_large_k_reemit(self):
        from lighthead.bounds.screening.kernels import reemit_large
        m,n=self.m,self.n
        actual=torch.tensor(2,device=self.dev,dtype=torch.int32)
        runtime_k=torch.full((m,),20,device=self.dev,dtype=torch.int32)
        self.t[:2]=torch.tensor([-.5,.5],device=self.dev)
        self.ids.fill_(-1);self.ct.zero_()
        bad=torch.zeros(1,device=self.dev,dtype=torch.int32)
        reemit_large[(2,m)](self.hi,self.sm,self.t,runtime_k,self.ids,self.ct,bad,
            n,self.s,256,ActualM=actual,num_warps=4)
        self.assertEqual(bad.item(),0)
        self.compare(actual,False)

    def test_corrupt_terminal_list_fails_closed(self):
        from lighthead.bounds.screening.sparse_mask import sparse_validate_mask
        # Duplicate across blocks, out-of-range ID, and seed in the terminal.
        self.ids[0,128]=self.ids[0,0]
        self.ids[1,0]=self.n
        self.ids[2,0]=0
        bad=torch.zeros(self.m,device=self.dev,dtype=torch.int32)
        counts=sparse_validate_mask(self.lo,self.hi,self.sm,self.t,self.sm.clone(),
            self.ids,self.ct,bad,self.s,rowwise=True)
        self.assertEqual(bad.tolist(),[1,1,1])
        self.assertTrue(bool((counts<self.ct+self.s).all()))

    def test_invalid_endpoint_and_overflow_fail_closed(self):
        from lighthead.bounds.screening.sparse_mask import sparse_validate_mask
        self.hi[0,self.ids[0,0]]=float('nan')
        self.lo[1,self.ids[1,0]]=3.
        self.ct[2]=self.n+1
        bad=torch.zeros(self.m,device=self.dev,dtype=torch.int32)
        sparse_validate_mask(self.lo,self.hi,self.sm,self.t,self.sm.clone(),
            self.ids,self.ct,bad,self.s,rowwise=True)
        self.assertEqual(bad.tolist(),[1,1,1])


if __name__=='__main__':unittest.main()
