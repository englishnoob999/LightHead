"""Compare persistent queue against the existing refinement kernel, on GPU."""
import unittest
from types import SimpleNamespace
try:
    import torch
except ImportError:torch=None

@unittest.skipUnless(torch is not None and torch.cuda.is_available(),"CUDA required")
class TestCudaBalance(unittest.TestCase):
    def test_equivalence(self):
        from .refine_balance import launch_balanced
        from lighthead.core.metadata.kernels import refine_three
        import triton as tr
        m,n,d,g,ng=16,128,256,256,1
        dev='cuda'
        head=SimpleNamespace(n=n,g=g,ng=ng,acc=.001,warps=4,
                             wn=torch.ones(n,device=dev))
        hp=torch.randint(-3,4,(m,d),device=dev).half()
        an=torch.full((m,ng),64.,device=dev);hn=torch.full((m,),64.,device=dev)
        ids=torch.arange(n,device=dev,dtype=torch.int32).expand(m,n).contiguous()
        count=torch.tensor([128,0,9,21,1,89,0,5,8,33,77,13,6,0,22,17],device=dev,dtype=torch.int32)
        planes=[(torch.randint(0,256,(n,d//8),device=dev,dtype=torch.uint8),
                 torch.full((n,d//g),.5,device=dev,dtype=torch.float16),
                 torch.full((n,ng),1.,device=dev)) for _ in range(3)]
        threshold=torch.zeros(m,device=dev)
        actual=torch.full((),14,device=dev,dtype=torch.int32)
        def run(balance,rowwise,plan):
            zl=torch.zeros((m,n),device=dev);zh=torch.zeros_like(zl)
            lo=torch.full((m,n),-1000.,device=dev,dtype=torch.float16);hi=torch.full_like(lo,1000.)
            dst=torch.empty_like(ids);nc=torch.zeros_like(count)
            bad=torch.zeros(m if rowwise else 1,device=dev,dtype=torch.int32)
            stats=None
            if balance:
                stats=launch_balanced(head,hp,an,hn,ids,count,planes[:plan],zl,zh,lo,hi,threshold,dst,nc,bad,
                    rowwise=rowwise,actual_m=actual,config=(32,4))
            else:
                ps=planes[:plan]+[planes[plan-1]]*(3-plan)
                refine_three[(32,m)](hp,an,hn,ids,count,*[z for p in ps for z in p],head.wn,
                    zl,zh,lo,hi,threshold,dst,nc,bad,bad,bad,bad,bad,bad,bad,bad,bad,n,d,g,ng,head.acc,
                    tr.next_power_of_2(d),tr.next_power_of_2(ng),32,False,plan,rowwise,
                    ActualM=actual,num_warps=4,enable_fp_fusion=False)
            return zl,zh,lo,hi,nc,bad,dst,stats
        def compare(a,b):
            for x,y in zip(a[:6],b[:6]):self.assertTrue(torch.equal(x,y))
            for r in range(m):
                na=int(a[4][r]);nb=int(b[4][r])
                self.assertEqual(na,nb)
                self.assertTrue(torch.equal(a[6][r,:na].sort().values,b[6][r,:nb].sort().values))
        for rowwise in (False,True):
            for plan in (2,3):
                a=run(False,rowwise,plan);b=run(True,rowwise,plan)
                self.assertGreater(int(b[-1]['jobs'].item()),32)
                self.assertGreater(int(b[-1]['queue'].item()),32)
                compare(a,b)
        # Warm and capture the load-balanced path, then replace the candidate
        # population and actual row count without rebuilding the graph.
        side=torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):run(True,True,2)
        torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):b=run(True,True,2)
        graph.replay();compare(run(False,True,2),b)
        actual.fill_(3);count.zero_();count[1:2].fill_(12)
        graph.replay();compare(run(False,True,2),b)
        self.assertEqual(int(b[-1]['jobs'].item()),12)
        self.assertEqual(int(b[-1]['chunk'].item()),1)
        count.zero_();graph.replay()
        compare(run(False,True,2),b)
        self.assertEqual(int(b[-1]['jobs'].item()),0)
if __name__=='__main__':unittest.main()
