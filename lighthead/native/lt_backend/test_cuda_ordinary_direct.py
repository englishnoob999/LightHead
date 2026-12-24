"""Exact ordinary packet, unresolved-only Native union, padding and replay."""
import unittest
from types import SimpleNamespace
try:
    import torch
    import triton
    CUDA=torch.cuda.is_available()
except ImportError:
    CUDA=False

@unittest.skipUnless(CUDA,'requires CUDA/Triton')
class OrdinaryDirectGPU(unittest.TestCase):
    def fixture(self):
        from lighthead.native.lt_backend.ordinary_direct import execute_exact_direct
        m,n,d,s,c=4,512,32,4,256
        dev='cuda'
        x=torch.ones((m,d),device=dev,dtype=torch.float16)
        w=torch.arange(1,n+1,device=dev,dtype=torch.float16)[:,None].expand(n,d).contiguous()
        logits=torch.nn.functional.linear(x,w)
        # Each row has a complete top-k support. The large second row
        # cannot fit the direct packet; its Native union must exclude
        # the other rows' unrelated low candidates.
        seed=torch.tensor([[508,509,510,511]]*m,device=dev,dtype=torch.long)
        terminal=torch.zeros((m,n),device=dev,dtype=torch.int32)
        counts=torch.tensor([1,140,2,1],device=dev,dtype=torch.int32)
        mask=torch.zeros((m,n),device=dev,dtype=torch.bool)
        mask.scatter_(1,seed,True)
        for r,ids in enumerate(([200],list(range(140)),[201,202],[203])):
            terminal[r,:len(ids)]=torch.tensor(ids,device=dev,dtype=torch.int32)
            mask[r,ids]=True
        state=dict(seed=seed,seed_lower=logits.gather(1,seed).float(),
            seed_upper=logits.gather(1,seed).float(),terminal_ids=terminal,terminal=counts,
            mask=mask,lower=logits.clone(),upper=logits.clone(),hn=torch.ones(m,device=dev))
        h=SimpleNamespace(w=w,n=n,wn=torch.ones(n,device=dev),acc=0.,
           native_linear=lambda a,b:torch.nn.functional.linear(a,b),
           performance_seed_mode='directed',sparse_initial_store=True)
        def gather(ids,count,cap,bad):
            live=torch.arange(cap,device=dev)<count
            safe=torch.where(live,ids,0).clamp(0,n-1).long()
            return torch.where(live[:,None],w[safe],0.)
        path=SimpleNamespace(x=x,head=h,m=m,n=n,d=d,capmax=c,seed_count=s,policy='qualified',
            _keys={c:torch.empty((m,c),device=dev,dtype=torch.int32)},
            _values={c:torch.empty((m,c),device=dev,dtype=torch.float16)},
            route=torch.zeros((),device=dev,dtype=torch.int32),
            used_capacity=torch.zeros(m,device=dev,dtype=torch.int32),
            enabled=torch.ones(1,device=dev,dtype=torch.bool),force=torch.zeros((),device=dev,dtype=torch.bool),
            active_m=torch.tensor(4,device=dev,dtype=torch.int32),
            sampler=SimpleNamespace(K=torch.full((m,),2,device=dev,dtype=torch.int32)),gather=gather)
        bad=torch.zeros(1,device=dev,dtype=torch.int32)
        return execute_exact_direct,path,state,bad,logits

    def check(self,p,state,ref,actual=4):
        c=p.capmax
        for row in range(actual):
            keys=p._keys[c][row];vals=p._values[c][row];present=keys<p.n
            ids=keys[present].long()
            self.assertTrue(torch.equal(vals[present],ref[row,ids]))
            self.assertTrue(torch.equal(ids[vals[present]>=ref[row].topk(2).values[-1]].sort().values,
                                         ref[row].topk(2).indices.sort().values))
        self.assertTrue(bool((p._keys[c][actual:]==p.n).all().item()))
        self.assertEqual(int(p.route.item()),1)
        self.assertEqual(int(p.packed_count.item()),144)

    def test_unresolved_union_and_force(self):
        run,p,s,bad,ref=self.fixture()
        eager=lambda flag,body:body() if bool(flag.item()) else None
        run(p,s,bad,eager);self.check(p,s,ref)
        p.active_m.fill_(2);run(p,s,bad,eager);self.check(p,s,ref,2)
        p.force.fill_(True);run(p,s,bad,eager)
        self.assertEqual(int(p.route.item()),0)

    def test_graph_replay(self):
        from lighthead.integration.graph_runtime.conditional import capture_if
        g=torch.cuda.CUDAGraph()
        if not hasattr(g,'begin_capture_to_if_node'):self.skipTest('conditional CUDA graph unavailable')
        run,p,s,bad,ref=self.fixture()
        side=torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):run(p,s,bad,lambda pred,body:body())
        torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
        with torch.cuda.graph(g):
            run(p,s,bad,lambda pred,body:capture_if(g,pred,body))
        g.replay();self.check(p,s,ref)
        p.active_m.fill_(2);g.replay();self.check(p,s,ref,2)
        p.force.fill_(True);g.replay()
        self.assertEqual(int(p.route.item()),0)
        p.force.zero_();p.active_m.fill_(4);g.replay();self.check(p,s,ref)

if __name__=='__main__':unittest.main()
