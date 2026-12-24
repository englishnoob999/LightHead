"""GPU proof and replay checks for the experimental first-residual prefilter."""
import unittest
try:
    import torch
    CUDA=torch.cuda.is_available()
except ImportError:
    CUDA=False


@unittest.skipUnless(CUDA,'CUDA required')
class TensorCoreRefineGPU(unittest.TestCase):
    def test_integer_prefilter_and_graph_replay(self):
        from .tc_refine import prefilter
        from .norm_int8 import quantize_norms
        m,n,d,qg,ng=19,257,256,64,5
        dev='cuda';torch.manual_seed(41)
        h=(torch.randn(m,d,device=dev)*2).half()
        h[0].zero_() # exact cutoff ties
        h[1,0]=2**-24 # binary16 subnormal
        h[2,0]=65504. # wide dynamic range (conservative rejection only)
        p=torch.randint(0,256,(n,d//8),device=dev,dtype=torch.uint8)
        s=(torch.rand(n,d//qg,device=dev)*.0625).half()
        an=torch.rand(m,ng,device=dev)*.25;an[0].zero_()
        rn=torch.rand(n,ng,device=dev)*.25
        meta=quantize_norms(rn)
        hn=h.float().norm(dim=1);wn=torch.rand(n,device=dev)
        zh=torch.zeros(m,n,device=dev)
        lo=torch.full((m,n),-65504.,device=dev,dtype=torch.float16);hi=torch.empty_like(lo)
        t=torch.zeros(m,device=dev)
        # Overlapping, partially disjoint candidates; tails in the last tile.
        ids=torch.full((m,n),-1,device=dev,dtype=torch.int32)
        for row in range(m):
            ids[row,:60]=(torch.arange(60,device=dev)+row*7)%n
        count=torch.full((m,),60,device=dev,dtype=torch.int32)
        dst=torch.empty_like(ids);nc=torch.zeros_like(count);bad=torch.zeros_like(count)
        real=torch.full((),m,device=dev,dtype=torch.int32)
        acc=.0001
        # The products are binary16, and FP64 is more than sufficient for
        # this small domain. Reference an exact real-dot upper endpoint,
        # not another Tensor Core implementation with the same error.
        j=torch.arange(d,device=dev)
        signs=((p[:,j//8].int()>>(j%8))&1)*2-1
        w=signs.double()*s[:,j//qg].double()
        reference=(h.double()@w.T+an.double()@rn.double().T+
                   hn.double()[:,None]*wn.double()[None,:]*acc).half().float()
        def run(cap=257):
            hi.fill_(65504.);bad.zero_()
            return prefilter(h,an,hn,wn,zh,lo,hi,t,ids,count,dst,nc,bad,p,s,meta,acc,
                             qg=qg,rowwise=True,actual_m=real,capacity=cap)
        def check(rows,overflow=False):
            self.assertFalse(bool(bad.any().item()))
            total_dropped=0
            for row in range(m):
                k=int(nc[row].item())
                if row>=rows:
                    self.assertEqual(k,0);continue
                original=set(ids[row,:60].tolist())
                got=set(dst[row,:k].tolist())
                self.assertEqual(len(got),k)
                self.assertTrue(got<=original)
                if overflow:self.assertEqual(got,original)
                dropped=original-got
                for token in dropped:
                    self.assertLess(float(hi[row,token]),0.)
                    self.assertGreaterEqual(float(hi[row,token]),float(reference[row,token]))
                total_dropped+=len(dropped)
                if row==0:self.assertEqual(got,original)
            return total_dropped
        side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):run()
        torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):union=run()
        for rows in (m,1,16,0,7,m):
            real.fill_(rows);g.replay()
            removed=check(rows)
            if rows==m:self.assertGreater(removed,0)
            expected=[len(set(ids[i:min(i+16,rows),:60].flatten().tolist())) if i<rows else 0 for i in (0,16)]
            self.assertEqual(union.tolist(),expected)
        # Overflow leaves the candidate lists intact, never partial.
        real.fill_(m);u=run(4);self.assertTrue(bool((u>4).all()));check(m,True)
        # Duplicates mark the affected row as bad.
        ids[0,1]=ids[0,0];run()
        self.assertNotEqual(int(bad[0].item()),0)


if __name__=='__main__':unittest.main()
