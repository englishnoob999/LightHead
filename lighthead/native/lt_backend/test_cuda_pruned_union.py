"""Fused interval pruning preserves ties, row masks, and legacy lists."""
import unittest
try:
    import torch
    CUDA=torch.cuda.is_available()
except ImportError:
    CUDA=False


@unittest.skipUnless(CUDA,'CUDA required')
class PrunedUnionGPU(unittest.TestCase):
    def test_graph_replay_mixed_pruned_and_legacy(self):
        from .stochastic_direct import _finalize
        from lighthead.bounds.screening.sparse_union import compact
        m,c,n,s=3,4,16,2
        dev='cuda'
        keys=torch.tensor([[1,2,3,4],[5,6,7,8],[9,10,11,12]],device=dev,dtype=torch.int32)
        lo=torch.tensor([[9.,8.,7.,0.]]*m,device=dev)
        hi=torch.tensor([[9.,8.5,8.,0.],[9.,8.,7.,0.],[9.,8.,7.,0.]],device=dev)
        terminal=torch.full((m,),2,device=dev,dtype=torch.int32)
        counts=torch.full((m,),4,device=dev,dtype=torch.int32)
        screen=torch.zeros(m,device=dev,dtype=torch.int32);screen[2:3].fill_(1)
        force=torch.zeros((),device=dev,dtype=torch.bool)
        enabled=torch.ones(1,device=dev,dtype=torch.bool)
        k=torch.full((m,),2,device=dev,dtype=torch.int32)
        seeds=keys[:,:s].to(torch.int64).contiguous()
        terminals=torch.zeros((m,n),device=dev,dtype=torch.int32)
        terminals[:,:2].copy_(keys[:,s:])
        original=torch.zeros((m,n),device=dev,dtype=torch.bool)
        original.scatter_(1,keys.long(),True)
        mask=original.clone()
        pruned=torch.empty_like(keys);pc=torch.empty_like(counts)
        output=torch.empty_like(keys);raw=torch.empty_like(lo,dtype=torch.float16)
        bad=torch.empty_like(counts);emitted=torch.empty_like(counts)
        union_ids=torch.empty(n,device=dev,dtype=torch.int32)
        union_count=torch.zeros(1,device=dev,dtype=torch.int32)
        union_bad=torch.zeros_like(union_count)
        labels=torch.tensor([0,0,-1],device=dev,dtype=torch.int32)
        def run():
            mask.copy_(original);counts.fill_(4);union_count.zero_();union_bad.zero_()
            _finalize[(m,)](keys,lo,hi,terminal,counts,screen,force,enabled,
                output,raw,bad,k,emitted,n,s,c,c,True,
                PrunedKeys=pruned,PrunedCount=pc,Mask=mask,num_warps=4)
            state=dict(seed=seeds,terminal_ids=terminals,terminal=terminal,mask=mask,
                       pruned_union_keys=pruned,pruned_union_count=pc)
            compact(state,union_ids,union_count,union_bad,n,m,n,rows=labels,group=0)
        run();torch.cuda.synchronize()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):run()
        g.replay()
        self.assertEqual(pc.tolist(),[3,-1,-1])
        self.assertEqual(counts.tolist(),[3,4,4])
        self.assertEqual(sorted(pruned[0,:3].tolist()),[1,2,3])
        self.assertFalse(bool(mask[0,4].item()))
        self.assertTrue(bool(mask[0,3].item())) # equality with kth lower survives
        self.assertEqual(int(union_bad.item()),0)
        self.assertEqual(sorted(union_ids[:int(union_count.item())].tolist()),[1,2,3,5,6,7,8])
        # Replay with exact top-2: original mask/list/count are restored.
        hi[0].copy_(lo[0]);g.replay()
        self.assertEqual(pc.tolist(),[-1,-1,-1])
        self.assertTrue(torch.equal(mask,original))
        self.assertEqual(counts.tolist(),[4,4,4])
        self.assertEqual(sorted(union_ids[:int(union_count.item())].tolist()),[1,2,3,4,5,6,7,8])
