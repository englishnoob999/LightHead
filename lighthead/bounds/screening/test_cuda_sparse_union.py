"""Compare sparse-list atomic compaction with the original dense mask union."""
import unittest
try:
    import torch
    CUDA=torch.cuda.is_available()
except ImportError:
    CUDA=False


@unittest.skipUnless(CUDA,'CUDA required')
class SparseUnionGPU(unittest.TestCase):
    def test_graph_replay_membership_padding_and_overflow(self):
        import triton as tr
        from .sparse_union import compact
        from .kernels import union_compact
        dev='cuda';m,n,s=17,259,4;cap=32
        seed=torch.arange(s,device=dev,dtype=torch.long)[None,:].expand(m,s).contiguous()
        terminal=torch.full((m,n),-1,device=dev,dtype=torch.int32)
        # Cross-row duplicates, two distinct IDs in the same bitset word,
        # end-of-vocabulary IDs, and actual-row shrink/grow.
        terminal[:,0]=32;terminal[:,1]=33
        terminal[:,2]=torch.arange(m,device=dev,dtype=torch.int32)+80
        terminal[:,3]=n-1
        count=torch.full((m,),4,device=dev,dtype=torch.int32)
        mask=torch.zeros((m,n),device=dev,dtype=torch.bool)
        mask.scatter_(1,seed,True);mask.scatter_(1,terminal[:,:4].long(),True)
        state=dict(seed=seed,terminal_ids=terminal,terminal=count,mask=mask)
        real=torch.full((),m,device=dev,dtype=torch.int32)
        got=torch.empty(cap,device=dev,dtype=torch.int32)
        ref=torch.empty(cap,device=dev,dtype=torch.int32)
        nc=torch.zeros(1,device=dev,dtype=torch.int32);nr=torch.zeros_like(nc)
        bc=torch.zeros_like(nc);br=torch.zeros_like(nc)
        def run():
            nc.zero_();nr.zero_();bc.zero_();br.zero_()
            compact(state,got,nc,bc,n,m,cap,real)
            union_compact[(tr.cdiv(n,64),)](mask,ref,nr,br,n,m,tr.next_power_of_2(m),cap,64,ActualM=real,num_warps=4)
        side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):run()
        torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):run()
        for a in (17,1,9,16,0,17):
            real.fill_(a);graph.replay()
            k=int(nr.item())
            self.assertEqual(int(nc.item()),k)
            self.assertFalse(bool(bc.item()));self.assertFalse(bool(br.item()))
            self.assertTrue(torch.equal(got[:k].sort().values,ref[:k].sort().values))
        # Missing from validated mask -> fail closed.
        mask[0,32]=False;real.fill_(1);graph.replay()
        self.assertNotEqual(int(bc.item()),0)
        mask[0,32]=True
        # Overflow keeps the full union count; the route planner falls back.
        real.fill_(17)
        for row in range(m):
            terminal[row,:4]=torch.arange(4,device=dev,dtype=torch.int32)+8+4*row
        mask.zero_();mask.scatter_(1,seed,True);mask.scatter_(1,terminal[:,:4].long(),True)
        graph.replay()
        self.assertEqual(int(nc.item()),s+4*m)
        self.assertGreater(int(nc.item()),cap)
        self.assertEqual(int(nr.item()),int(nc.item()))


if __name__=='__main__':unittest.main()
