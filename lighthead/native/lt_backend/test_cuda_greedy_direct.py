"""Small GPU smoke test for per-row direct/rescue/dense routing.

Run manually on a CUDA environment with Torch and Triton installed:
  python -m lighthead.native.lt_backend.test_cuda_greedy_direct
The fake Native backend has exactly representable integer projections; this
checks kernel routing/tie/overwrite behavior, not real Native qualification.
"""
import unittest
from types import SimpleNamespace
try:
    import torch
except ImportError:
    torch=None


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA required")
class TestCudaGreedyDirect(unittest.TestCase):
    def make_case(self, *, mapped=False, acc=0., bad_last=False, force=False):
        from .greedy_direct import execute_greedy_direct
        import torch.nn.functional as F
        m,n,d=3,8,256
        device='cuda'
        weights=torch.zeros((n,d),device=device,dtype=torch.float16)
        weights[:,0]=torch.arange(n,device=device,dtype=weights.dtype)
        x=torch.zeros((m,d),device=device,dtype=weights.dtype)
        x[:,0]=torch.tensor([1.,-1.,0.],device=device,dtype=x.dtype)
        head=SimpleNamespace(w=weights,wn=weights.float().norm(dim=1),acc=acc,
                             native_linear=lambda h,w:F.linear(h,w))
        targets=torch.arange(n-1,-1,-1,device=device,dtype=torch.int32) if mapped else None
        calls=[]
        def stock_draft(h):
            calls.append('dense')
            logits=F.linear(h,weights)
            maximum=logits.max(dim=1,keepdim=True).values
            return torch.where(logits==maximum,targets[None,:],2147483647).min(dim=1).values.long()
        def gather(ids,count,cap,bad):
            # The actual Native graph gathers without copying to the host.
            rows=int(count.item())
            padded=torch.zeros((cap,d),device=device,dtype=weights.dtype)
            padded[:rows]=weights.index_select(0,ids[:rows].long())
            return padded
        path=SimpleNamespace(x=x,head=head,m=m,n=n,d=d,seed_count=1,capmax=n,
                             draft_targets=targets,greedy_target=not mapped,
                             draft_tokens=torch.empty(m,device=device,dtype=torch.int64),
                             target_tokens=torch.empty((m,3),device=device,dtype=torch.int64),
                             route=torch.zeros((),device=device,dtype=torch.int32),
                             route_counts=torch.zeros(7,device=device,dtype=torch.int64),
                             used_capacity=torch.zeros(m,device=device,dtype=torch.int32),
                             policy='qualified', fp64=False,
                             enabled=torch.ones(1,device=device,dtype=torch.bool),
                             force=torch.tensor(force,device=device,dtype=torch.bool),
                             stock_draft_tokens=stock_draft,gather=gather)
        terminal=torch.full((m,n),-1,device=device,dtype=torch.int32)
        terminal[:,:n-1]=torch.arange(1,n,device=device,dtype=torch.int32)
        lo=torch.full((m,n),-10000.,device=device)
        hi=torch.full_like(lo,10000.)
        state=dict(hn=x.float().norm(dim=1),seed=torch.zeros((m,1),device=device,dtype=torch.int64),
                   seed_lower=lo[:,:1].contiguous(),seed_upper=hi[:,:1].contiguous(),
                   seed_values=torch.zeros((m,1),device=device),
                   terminal_ids=terminal,terminal=torch.full((m,),n-1,device=device,dtype=torch.int32),
                   counts=torch.full((m,),n,device=device,dtype=torch.int32),
                   mask=torch.ones((m,n),device=device,dtype=torch.bool),lower=lo,upper=hi,
                   bad=torch.tensor([0,0,int(bad_last)],device=device,dtype=torch.int32))
        def if_body(pred,body):
            if bool(pred.item()):
                body()
        output=execute_greedy_direct(path,if_body,state)
        logits=F.linear(x,weights)
        expected=stock_draft(x) if mapped else logits.argmax(dim=1,keepdim=True).expand(m,3)
        self.assertTrue(torch.equal(output,expected))
        counts=path.route_counts.cpu().tolist()
        self.assertEqual(sum(counts[3:]),m)
        return int(path.route.item()),counts,path.greedy_done.cpu().tolist()
    def test_direct_with_one_dense_row(self):
        route, counts, done=self.make_case(bad_last=True)
        self.assertEqual((route,counts[4],counts[6],done),(2,2,1,[True,True,False]))
    def test_native_rescue(self):
        route,counts,_=self.make_case(acc=1.)
        self.assertEqual(route,1)
        self.assertGreater(counts[5],0)
        self.assertEqual(counts[6],0)
    def test_force_dense(self):
        route,counts,done=self.make_case(force=True)
        self.assertEqual((route,counts[6],done),(0,3,[False,False,False]))
    def test_mapped_draft_tie_and_fallback(self):
        route,counts,done=self.make_case(mapped=True,bad_last=True)
        self.assertEqual((route,counts[6],done),(2,1,[True,True,False]))
if __name__=='__main__':
    unittest.main()
