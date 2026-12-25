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
        from .union_dispatch import compact_candidates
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
            compact_candidates(state,got,nc,bc,n,m,cap,use_sparse=True,actual_m=real)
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


    def test_spec_group_membership_retry_graph_and_overflow(self):
        import triton as tr
        from .union_dispatch import compact_candidates
        from .kernels import union_compact
        dev='cuda';m,n,s=17,259,4;cap=12
        seed=torch.arange(s,device=dev,dtype=torch.long)[None,:].expand(m,s).contiguous()
        terminal=torch.full((m,n),-1,device=dev,dtype=torch.int32)
        # Two shared IDs (same bitset word), one unique ID per row.
        terminal[:,0]=32;terminal[:,1]=33
        terminal[:,2]=torch.arange(m,device=dev,dtype=torch.int32)+80
        count=torch.full((m,),3,device=dev,dtype=torch.int32)
        mask=torch.zeros((m,n),device=dev,dtype=torch.bool)
        mask.scatter_(1,seed,True);mask.scatter_(1,terminal[:,:3].long(),True)
        state=dict(seed=seed,terminal_ids=terminal,terminal=count,mask=mask)
        real=torch.full((),m,device=dev,dtype=torch.int32)
        labels=torch.full((m,),-1,device=dev,dtype=torch.int32)
        pending=torch.zeros(m,device=dev,dtype=torch.bool)
        # Launch the primary group, two independent group selections (retry
        # semantics), and ordinary boolean pending mask in a single replay.
        outputs=[]
        for _ in range(3):
            got=torch.empty(cap,device=dev,dtype=torch.int32)
            ref=torch.empty_like(got)
            nc=torch.zeros(1,device=dev,dtype=torch.int32);nr=torch.zeros_like(nc)
            bc=torch.zeros_like(nc);br=torch.zeros_like(nc)
            outputs.append((got,ref,nc,nr,bc,br))

        def run():
            for (group,output) in zip((0,1,None),outputs):
                got,ref,nc,nr,bc,br=output
                nc.zero_();nr.zero_();bc.zero_();br.zero_()
                # group=None keeps the historical True/False Rows API.
                compact_candidates(state,got,nc,bc,n,m,cap,use_sparse=True,actual_m=real,
                        rows=labels if group is not None else pending,group=group)
                compact_candidates(state,ref,nr,br,n,m,cap,use_sparse=False,actual_m=real,
                    rows=labels if group is not None else pending,group=group,
                    dense_rows=labels,dense_group=0 if group is None else group)
        side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):run()
        torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):run()

        def stage(a,g):
            real.fill_(a)
            labels.copy_(torch.tensor(g,device=dev,dtype=torch.int32))
            pending.copy_(labels==0)
            graph.replay()

        for a,g in ((17,[0,1,-1,2]*4+[1]),(5,[0,1,-1,2]*4+[1]),
                    (17,[0]*17),(17,[1]*17),(17,[-1]*17),
                    (0,[0]*17),(17,[0,1,-1,2]*4+[1])):
            stage(a,g)
            for group,output in zip((0,1,0),outputs):
                got,ref,nc,nr,bc,br=output
                chosen=[i for i in range(a) if g[i]==group]
                expected=set(range(s))|{32,33}|{80+i for i in chosen} if chosen else set()
                k=len(expected)
                self.assertEqual(int(nc.item()),k)
                self.assertEqual(int(nr.item()),k)
                self.assertEqual(int(bc.item()),0)
                self.assertEqual(int(br.item()),0)
                ids=got[:min(k,cap)].tolist()
                self.assertEqual(len(set(ids)),min(k,cap))
                self.assertTrue(set(ids)<=expected)
                if k<=cap:
                    self.assertEqual(set(ids),expected)
                    self.assertTrue(torch.equal(got[:k].sort().values,ref[:k].sort().values))

        # Invalid IDs belonging to excluded / padded rows never poison other
        # groups. The same invalid row selected for a retry fails closed.
        terminal[2,0]=-1
        stage(17,[0,1,-1,2]*4+[1])
        self.assertEqual(int(outputs[0][4].item()),0)
        self.assertEqual(int(outputs[1][4].item()),0)
        stage(2,[0,1,1,2]*4+[1])
        self.assertEqual(int(outputs[1][4].item()),0)
        stage(17,[0,1,1,2]*4+[1])
        self.assertEqual(int(outputs[0][4].item()),0)
        self.assertNotEqual(int(outputs[1][4].item()),0)
        terminal[2,0]=32

        # A listed ID missing from its validated mask also fails closed only
        # for the group that contains it.
        mask[1,32]=False
        stage(17,[0,1,-1,2]*4+[1])
        self.assertEqual(int(outputs[0][4].item()),0)
        self.assertNotEqual(int(outputs[1][4].item()),0)


    def test_dense_group_uses_existing_label_mask(self):
        from .union_dispatch import compact_candidates
        m,n=4,16
        mask=(torch.arange(m,device='cuda')[:,None]==torch.arange(n,device='cuda')[None,:]).contiguous()
        ids=torch.empty(n,device='cuda',dtype=torch.int32)
        count=torch.zeros(1,device='cuda',dtype=torch.int32)
        bad=torch.zeros_like(count)
        real=torch.tensor(2,device='cuda',dtype=torch.int32)
        labels=torch.tensor([0,0,-1,-1],device='cuda',dtype=torch.int32)
        state={'mask':mask}
        compact_candidates(state,ids,count,bad,n,m,n,use_sparse=False,actual_m=real,
                           rows=labels,group=0,dense_uses_actual_m=False)
        self.assertEqual(count.item(),2)
        self.assertEqual(set(ids[:2].tolist()),{0,1})

if __name__=='__main__':unittest.main()

