"""CUDA graph regression for the small-M draft argmax certificate."""
import unittest
from types import SimpleNamespace
try:
    import torch
    CUDA=torch.cuda.is_available()
except ImportError:
    CUDA=False


@unittest.skipUnless(CUDA,'CUDA required')
class DraftSmallRescueGPU(unittest.TestCase):
    def test_capture_partial_ambiguous_and_force(self):
        import torch.nn.functional as F
        from lighthead.native.lt_backend.draft_small_rescue import finish_small_draft
        from lighthead.integration.graph_runtime.conditional import capture_if
        dev='cuda';m,n,d,q=16,16,256,4
        w=torch.zeros((n,d),device=dev,dtype=torch.float16)
        w[:,0]=torch.arange(n,device=dev,dtype=torch.float16)
        x=torch.zeros((m,d),device=dev,dtype=torch.float16)
        x[:,0].fill_(1.)
        x[1:2,0].fill_(-1.)
        x[2:3].zero_() # all local logits tie, mapping reverses tie order
        targets=torch.arange(n-1,-1,-1,device=dev,dtype=torch.int32)
        path=SimpleNamespace(x=x,m=m,n=n,head=SimpleNamespace(w=w,wn=w.float().norm(dim=1),acc=1e-5),
             draft_rescue_q=q,draft_rescue_stats=torch.zeros(4,device=dev,dtype=torch.int64),
             draft_targets=targets,draft_tokens=torch.full((m,),-1,device=dev,dtype=torch.long),
             force=torch.zeros((),device=dev,dtype=torch.bool))
        state=dict(hn=x.float().norm(dim=1))
        incoming=torch.ones(m,device=dev,dtype=torch.bool);incoming[:2].zero_()
        done=incoming.clone()
        fallback=torch.ones((),device=dev,dtype=torch.bool)
        def run(if_body):
            done.copy_(incoming);fallback.copy_((~done).any())
            finish_small_draft(path,if_body,state,done,fallback)
        side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):run(lambda pred,body:body())
        torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):run(lambda pred,body:capture_if(graph,pred,body))
        logits=F.linear(x,w)
        expected=torch.where(logits==logits.max(dim=1,keepdim=True).values,
                             targets[None,:],2147483647).min(dim=1).values.long()
        for rows,force,certified in (([0,1],False,[0,1]),([2],False,[]),
                 ([0,1,2],False,[0,1]),([0,1,3,4,5],False,[]),([0],True,[]),([],False,[])):
            incoming.fill_(True)
            if rows:incoming[rows]=False
            path.force.fill_(force);path.draft_tokens.fill_(-1);path.draft_rescue_stats.zero_()
            graph.replay()
            want=incoming.clone()
            if certified:want[certified]=True
            self.assertTrue(torch.equal(done,want))
            self.assertEqual(bool(fallback.item()),not bool(want.all().item()))
            self.assertEqual(int(path.draft_rescue_stats[2].item()),len(certified))
            if certified:
                self.assertTrue(torch.equal(path.draft_tokens[certified],expected[certified]))
            self.assertTrue(bool((path.draft_tokens[incoming]==-1).all()))
            self.assertTrue(bool((path.draft_tokens[~want]==-1).all()))
            self.assertEqual(int(path.draft_rescue_stats[3].item()),int(not bool(want.all().item())))

if __name__=='__main__':unittest.main()
