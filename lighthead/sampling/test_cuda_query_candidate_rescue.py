"""GPU test: few-row native sampler rescue without re-projecting the head."""
import os,unittest
from unittest.mock import patch
try:
    import torch
    CUDA=torch.cuda.is_available()
except ImportError:
    CUDA=False


@unittest.skipUnless(CUDA,'CUDA required')
class QueryCandidateRescueGPU(unittest.TestCase):
    def test_candidate_only_matches_native_and_rejects_split_ties(self):
        from .sampler import BatchSampler
        from lighthead.integration.graph_runtime.conditional import capture_if
        dev='cuda';m,n,cap=8,128,8
        with patch.dict(os.environ,{'LIGHTHEAD_MODE':'performance','LIGHTHEAD_SERVING_CANDIDATE_RESCUE':'1'}):
            samp=BatchSampler(m,n,cap,dev,4,.95,.6,dynamic=True,dtype=torch.float16)
            ref=BatchSampler(m,n,cap,dev,4,.95,.6,dynamic=True,dtype=torch.float16)
            samp.enable_query_rescue(4,torch.float16)
        keys=torch.arange(cap,device=dev,dtype=torch.int32)[None,:].expand(m,cap).contiguous()
        scores=torch.arange(cap,device=dev,dtype=torch.float32).neg()[None,:].expand(m,cap).contiguous()
        samp.seeds.copy_(torch.arange(m,device=dev,dtype=torch.long)+71)
        samp.pos.fill_(37)
        ref.seeds.copy_(samp.seeds);ref.pos.copy_(samp.pos)
        head_good=torch.ones((),device=dev,dtype=torch.bool)
        # Candidate rows only; other tokens are already certified.
        samp.reason.zero_();samp.reason[2:3].fill_(1)
        def run(if_body):
            samp.scaled.copy_(scores);samp.token.fill_(-17);samp.route.fill_(2)
            flag=samp.plan_query_rescue(head_good)
            if_body(flag,lambda:samp.query_candidate_native(keys))
        side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):run(lambda pred,body:body())
        torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):run(lambda pred,body:capture_if(graph,pred,body))
        dense=torch.full((m,n),-torch.inf,device=dev,dtype=torch.float32)
        dense.scatter_(1,keys.long(),scores)
        ref.filtered.copy_(dense)
        ref.native(ref.filtered,already_scaled=True)
        graph.replay()
        self.assertEqual(int(samp.route.item()),5)
        self.assertEqual(int(samp.token[2].item()),int(ref.token[2].item()))
        self.assertTrue(bool((samp.token[torch.arange(m,device=dev)!=2]==-17).all()))
        # A native top-p split within equal logits must not commit a draw.
        scores[2:3].zero_();samp.P[2:3].fill_(.3)
        graph.replay()
        self.assertEqual(int(samp.route.item()),4)
        self.assertTrue(bool((samp.token==-17).all()))


if __name__=='__main__':unittest.main()
