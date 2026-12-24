"""TP2 gathered-packet rescue, full-width native sampler and replay safety."""
import unittest
try:
    import torch
    import triton
    import vllm
    HAS_GPU=torch.cuda.is_available()
except ImportError:
    HAS_GPU=False


@unittest.skipUnless(HAS_GPU,'requires CUDA, Triton and vLLM')
class TP2SamplerRescueGPU(unittest.TestCase):
    def test_bucket_plan_and_cutoff_tie(self):
        from .sync_kernels import mark_incomplete,query_sampler_plan,plan_sampler_rescue
        device='cuda'
        # Row 0 is complete, row 1 may have truncated a cutoff tie,
        # row 2 is an unresolved but complete support, row 3 is padding.
        keys=torch.tensor([[0,1,2,4,5,6]]*4,device=device,dtype=torch.int32)
        scores=torch.tensor([[4,2,0,3,1,-1],[4,3,3,2,1,0],
                             [4,2,0,3,1,-1],[9,9,9,9,9,9]],device=device,dtype=torch.float32)
        kth=torch.tensor([3.,3.,3.,9.],device=device)
        head=torch.ones((),device=device,dtype=torch.bool)
        good=torch.tensor([True,True,False,True],device=device)
        reason=torch.tensor([0,0,1,0],device=device,dtype=torch.int32)
        actual=torch.tensor(3,device=device,dtype=torch.int32)
        incomplete=torch.empty_like(good);truncated=torch.empty_like(good)
        mark_incomplete(keys,scores,kth,head,good,reason,3,8,actual,incomplete=incomplete,truncated=truncated)
        self.assertEqual(reason.tolist(),[0,4,1,0])
        self.assertEqual(incomplete.tolist(),[False,True,False,False])
        self.assertEqual(truncated.tolist(),[False,True,False,False])
        kind=torch.full_like(reason,2);limit=torch.tensor([4,1,4,0],device=device,dtype=torch.int32)
        tie_reason=torch.tensor([0,0,1,0],device=device,dtype=torch.int32)
        tie_good=good.clone()
        mark_incomplete(keys,scores,kth,head,tie_good,tie_reason,3,8,actual,tie_limit=limit,row_kind=kind,tie_policy=1,truncated=truncated)
        self.assertEqual(tie_reason.tolist(),[0,0,1,0])
        self.assertEqual(truncated.tolist(),[False,True,False,False])
        kind[1].fill_(3)
        mark_incomplete(keys,scores,kth,head,tie_good,tie_reason,3,8,actual,tie_limit=limit,row_kind=kind,tie_policy=1)
        self.assertEqual(tie_reason.tolist(),[0,4,1,0])
        retry=torch.empty_like(good);flag=torch.empty_like(head)
        route=torch.zeros_like(actual);count=torch.zeros_like(actual)
        rows=torch.empty(4,device=device,dtype=torch.int64)
        flags=torch.empty(2,device=device,dtype=torch.bool)
        query_sampler_plan(head,good,reason,retry,flag,route)
        self.assertEqual(route.item(),4)
        plan_sampler_rescue(retry,flag,rows,count,flags,(2,4))
        self.assertEqual(count.item(),0)
        reason[1].fill_(0);good[1].fill_(True)
        query_sampler_plan(head,good,reason,retry,flag,route)
        plan_sampler_rescue(retry,flag,rows,count,flags,(2,4))
        self.assertEqual(route.item(),0)
        self.assertEqual(count.item(),1)
        self.assertEqual(rows[0].item(),2)
        self.assertEqual(flags.tolist(),[True,False])

    def test_direct_exact_k_tie_mask_matches_full_gumbel(self):
        from lighthead.sampling.sampler_kernels import certify_rows,sample_rows
        from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
        dev='cuda';m=64;n=256;cap=6
        # Sort order of compact slots is deliberately unrelated to global
        # vocabulary IDs; the 3rd largest value is tied across four IDs.
        keys=torch.tensor([99,4,2,17,1,33],device=dev,dtype=torch.int32)[None,:].expand(m,-1).contiguous()
        vals=torch.tensor([3.,3.,5.,3.,3.,-2.],device=dev)[None,:].expand(m,-1).contiguous()
        head=torch.ones((),device=dev,dtype=torch.bool);force=torch.zeros_like(head)
        threshold=torch.empty(m,device=dev);kth=torch.empty_like(threshold)
        good=torch.empty(m,device=dev,dtype=torch.bool)
        reason=torch.empty(m,device=dev,dtype=torch.int32)
        limit=torch.empty_like(reason)
        mapping=torch.arange(m,device=dev,dtype=torch.int32)
        seeds=torch.arange(150,150+m,device=dev,dtype=torch.int64)
        pos=torch.arange(21,21+m,device=dev,dtype=torch.int64)
        temp=torch.ones(m,device=dev);out=torch.full((m,),-1,device=dev,dtype=torch.int64)
        certify_rows[(m,)](vals,keys,head,force,threshold,good,reason,cap,n,3,1.,0.,8,
                           TopKThreshold=kth,TopKTieLimit=limit,TOPK_TIE_POLICY=1,num_warps=4,enable_fp_fusion=False)
        sample_rows[(m,)](vals,keys,threshold,good,mapping,seeds,pos,out,cap,n,8,False,
                          TopKThreshold=kth,TopKTieLimit=limit,num_warps=4)
        self.assertTrue(good.all().item());self.assertTrue((limit==4).all().item())
        dense=torch.full((m,n),-torch.inf,device=dev)
        dense[:,2].fill_(5.);dense[:,1].fill_(3.);dense[:,4].fill_(3.)
        ref=gumbel_sample(dense,mapping,temp,seeds,pos,apply_temperature=False,is_drafting=False,use_fp64=False).reshape(-1)
        self.assertTrue(torch.equal(out,ref))

    def test_unknown_native_top_p_tie_invariant_token(self):
        from .sampler_token import repair_packet_tokens
        from types import SimpleNamespace
        from lighthead.native.lt_backend.spec_compact_path import filter_scaled
        from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
        dev='cuda';m=128;n=256;cap=6
        keys=torch.tensor([99,4,2,17,1,33],device=dev,dtype=torch.int32)[None,:].expand(m,-1).contiguous()
        vals=torch.tensor([3.,3.,4.,3.,3.,-2.],device=dev)[None,:].expand(m,-1).contiguous()
        s=SimpleNamespace(keys=keys,scaled=vals,
            K=torch.full((m,),5,device=dev,dtype=torch.int32),
            P=torch.full((m,),.75,device=dev),temperature=torch.ones(m,device=dev),
            mapping=torch.arange(m,device=dev,dtype=torch.int32),
            seeds=torch.arange(500,500+m,device=dev,dtype=torch.int64),
            pos=torch.arange(20,20+m,device=dev,dtype=torch.int64),
            reason=torch.ones(m,device=dev,dtype=torch.int32),
            good=torch.zeros(m,device=dev,dtype=torch.bool),
            token=torch.full((m,),-123,device=dev,dtype=torch.int64),
            query_token_repair=torch.empty(m,device=dev,dtype=torch.bool),
            query_truncated=torch.zeros(m,device=dev,dtype=torch.bool),
            force=torch.zeros((),device=dev,dtype=torch.bool),
            n=n,p=.75,dynamic=True,fp64=False,spec_filter_buffers={})
        s.reason[0].fill_(0);s.good[0].fill_(True)
        s.token[0].fill_(213)   # existing certified output untouched
        s.reason[1].fill_(4)    # incomplete/malformed packet untouched
        s.query_truncated[2].fill_(True) # even a policy-qualified truncated packet is not proof input
        full=torch.full((m,n),-100.,device=dev)
        full.scatter_(1,keys.long(),vals)
        stock=filter_scaled(full.clone(),s.K,s.P,owner=s)
        native=gumbel_sample(stock,s.mapping,s.temperature,s.seeds,s.pos,
                             apply_temperature=False,is_drafting=False,use_fp64=False).reshape(-1)
        # Simulate both possible tie-cutoff subsets at the same score.
        superset=torch.full_like(full,-torch.inf)
        superset.scatter_(1,keys.long(),vals.masked_fill(vals<3.,-torch.inf))
        all_winners=gumbel_sample(superset,s.mapping,s.temperature,s.seeds,s.pos,
                             apply_temperature=False,is_drafting=False,use_fp64=False).reshape(-1)
        repair_packet_tokens(s)
        proved=s.query_token_repair
        self.assertGreater(proved.sum().item(),0)
        self.assertLess(proved.sum().item(),m-2)
        self.assertFalse(proved[:3].any().item())
        self.assertEqual(s.token[0].item(),213)
        self.assertEqual(s.token[1].item(),-123)
        self.assertTrue((s.token[proved]==2).all().item())
        self.assertTrue(torch.equal(s.token[proved],native[proved]))
        self.assertTrue(torch.equal(s.token[proved],all_winners[proved]))
        # Ambiguous/other-winner rows were not committed.
        unproved=(~proved)&(s.reason==1)
        self.assertTrue((unproved&~s.query_truncated).any().item())
        self.assertTrue((s.token[unproved]==-123).all().item())
        s.reason.fill_(1);s.good.zero_();s.token.fill_(-123);s.force.fill_(True)
        repair_packet_tokens(s)
        self.assertFalse(s.query_token_repair.any().item())
        self.assertTrue((s.token==-123).all().item())

    def test_native_rescue_rows_and_graph(self):
        from .sampler import DeferredSampler
        from lighthead.integration.graph_runtime.conditional import capture_if
        from lighthead.native.lt_backend.spec_compact_path import filter_scaled
        from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
        device='cuda';m=8;n=256;cap=12
        s=DeferredSampler.__new__(DeferredSampler)
        s.m=m;s.n=n;s.cap=cap;s.fp64=False;s.dynamic=True;s.sampler_rescue=True
        s.token_repair=False;s.rescue_diagnostics=True;s.p=0.95
        s.spec_filter_buffers={}
        s.native_tie_policy=2
        s.keys=torch.arange(cap,device=device,dtype=torch.int32)[None,:].expand(m,-1).contiguous()
        s.scaled=(torch.arange(cap,device=device,dtype=torch.float32).flip(0)[None,:]+torch.arange(m,device=device,dtype=torch.float32)[:,None]/32).contiguous()
        s.K=torch.full((m,),5,device=device,dtype=torch.int32)
        s.P=torch.full((m,),0.95,device=device)
        s.temperature=torch.full((m,),0.6,device=device)
        s.mapping=torch.arange(m,device=device,dtype=torch.int32)
        s.seeds=torch.arange(101,101+m,device=device,dtype=torch.int64)
        s.pos=torch.arange(51,51+m,device=device,dtype=torch.int64)
        s.filtered=torch.empty((m,n),device=device)
        s.token=torch.full((m,),-123,device=device,dtype=torch.int64)
        s.route=torch.zeros((),device=device,dtype=torch.int32)
        s.head_good=torch.ones((),device=device,dtype=torch.bool)
        s.good=torch.ones(m,device=device,dtype=torch.bool)
        s.reason=torch.zeros(m,device=device,dtype=torch.int32)
        s.good[3:5].fill_(False);s.reason[3:5].fill_(1)
        dense=torch.full((m,n),-100.,device=device)
        dense.scatter_(1,s.keys.long(),s.scaled)
        stock=filter_scaled(dense.clone(),s.K,s.P,owner=s)
        ref=gumbel_sample(stock,s.mapping,s.temperature,s.seeds,s.pos,apply_temperature=False,is_drafting=False,use_fp64=False).reshape(-1)
        side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            s.finish_query_sampler(lambda pred,body:body())
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            s.finish_query_sampler(lambda pred,body:capture_if(g,pred,body))
        for rows in ((3,4),(0,1,2,3,4,5),(7,),()):
            s.token.fill_(-123);s.good.fill_(True);s.reason.zero_()
            for r in rows:s.good[r].fill_(False);s.reason[r].fill_(1)
            g.replay()
            self.assertEqual(s.route.item(),0)
            for r in range(m):
                self.assertEqual(s.token[r].item(),ref[r].item() if r in rows else -123)
        # Native support split by a top-p tie is not a safe packet commit.
        from .sync_kernels import check_rescue_support,rescue_support_status
        keys=s.keys[:1];vals=s.scaled[:1].clone()
        vals[0,:2].fill_(9)
        split=torch.full((1,n),-torch.inf,device=device)
        split[0,0].fill_(9)
        active=torch.ones(1,device=device,dtype=torch.bool)
        self.assertFalse(check_rescue_support(keys,vals,split,active,n).item())
        self.assertEqual(rescue_support_status(keys,vals,split,active,n).item(),2)
        one=torch.ones(1,device=device,dtype=torch.int32)
        # Exact-K ID rule, not a top-p tie split.
        self.assertTrue(check_rescue_support(keys,vals,split,active,n,one,1).item())
        split[0,0].fill_(-torch.inf);split[0,1].fill_(9)
        self.assertFalse(check_rescue_support(keys,vals,split,active,n,one,1).item())
