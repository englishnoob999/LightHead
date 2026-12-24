"""Run real GPU certificates against installed native filter / RNG."""
import itertools
import unittest
try:
    import torch
    import triton as tr
    CUDA=torch.cuda.is_available()
except ImportError:
    CUDA=False


@unittest.skipUnless(CUDA,'CUDA/Triton required')
class StochasticTokenGPU(unittest.TestCase):
    def test_interval_corners_against_native(self):
        from .stochastic_token import certify_tokens
        from vllm.v1.worker.gpu.sample.gumbel import apply_temperature,gumbel_sample
        from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
        dev='cuda';m,c,n=32,8,8
        gen=torch.Generator(device=dev).manual_seed(2027)
        midpoint=torch.randn((m,c),generator=gen,device=dev)*2
        # Nondegenerate intervals, no bitwise logit equality required.
        lo=(midpoint-.025).half().float();hi=(midpoint+.025).half().float()
        lo[0].copy_(torch.tensor([15.,4.,3.,2.,1.,0.,-1.,-2.],device=dev))
        hi[0].copy_(lo[0]+.05)
        lo[1].fill_(-100.);hi[1].fill_(100.)
        # The same arbitrary slot order must not affect the RNG.
        keys=torch.rand((m,c),generator=gen,device=dev).argsort(-1).int()
        count=torch.full((m,),c-1,device=dev,dtype=torch.int32)
        counts=count+1;bad=torch.zeros_like(count)
        force=torch.zeros((),device=dev,dtype=torch.bool)
        enabled=torch.ones(1,device=dev,dtype=torch.bool)
        k=torch.tensor(([1,2,3,4,5,8,3,5]*4),device=dev,dtype=torch.int32)
        p=torch.tensor(([.95,.95,.8,1.,.6,.9,.7,.99]*4),device=dev)
        temp=torch.tensor(([.6,1.,.8,1.,.5,1.5,.6,1.]*4),device=dev)
        mapping=torch.arange(m,device=dev,dtype=torch.int32)
        seeds=torch.arange(m,device=dev,dtype=torch.int64)+1270000
        pos=torch.arange(m,device=dev,dtype=torch.int64)+19
        lower=lo.clone();upper=hi.clone()
        apply_temperature(lower,mapping,temp);apply_temperature(upper,mapping,temp)
        done=torch.zeros(m,device=dev,dtype=torch.bool)
        tokens=torch.zeros(m,device=dev,dtype=torch.int64)
        for fp64 in (False,True):
            certify_tokens[(m,)](keys,lower,upper,count,counts,bad,force,enabled,k,p,temp,
                mapping,seeds,pos,done,tokens,n,1,c,c,fp64,True,.95,
                num_warps=4,enable_fp_fusion=False)
            self.assertTrue(bool(done[0].item()))
            self.assertFalse(bool(done[1].item()))
            self.assertGreater(int(done.sum().item()),m//4)
            for bits in itertools.product((False,True),repeat=c):
                pick=torch.tensor(bits,device=dev)
                raw=torch.where(pick,hi,lo)
                dense=torch.empty_like(raw).scatter_(1,keys.long(),raw)
                apply_temperature(dense,mapping,temp)
                masked=apply_top_k_top_p_pytorch(dense,k,p,allow_cpu_sync=False)
                ref=gumbel_sample(masked,mapping,temp,seeds,pos,apply_temperature=False,
                                  is_drafting=False,use_fp64=fp64)
                self.assertTrue(torch.equal(tokens[done],ref.reshape(-1)[done]))
            # Interior points and subset of rows retained in CUDA graphs.
            for mix in (.13,.5,.87):
                raw=(lo+(hi-lo)*mix).half().float()
                dense=torch.empty_like(raw).scatter_(1,keys.long(),raw)
                apply_temperature(dense,mapping,temp)
                masked=apply_top_k_top_p_pytorch(dense,k,p,allow_cpu_sync=False)
                ref=gumbel_sample(masked,mapping,temp,seeds,pos,apply_temperature=False,
                                  is_drafting=False,use_fp64=fp64)
                self.assertTrue(torch.equal(tokens[done],ref.reshape(-1)[done]))
        keys[0,1:2].copy_(keys[0,0:1])
        bad[2:3].fill_(1)
        certify_tokens[(m,)](keys,lower,upper,count,counts,bad,force,enabled,k,p,temp,
            mapping,seeds,pos,done,tokens,n,1,c,c,False,True,.95,num_warps=4,enable_fp_fusion=False)
        self.assertFalse(bool(done[0].item()))
        self.assertFalse(bool(done[2].item()))

    def test_mixed_token_certificate_native_union_and_sampler(self):
        from .test_cuda_ordinary_direct import OrdinaryDirectGPU
        from lighthead.sampling.sampler import BatchSampler
        run,path,state,bad,ref=OrdinaryDirectGPU().fixture()
        path.direct_token=True
        path.direct_rescue_caps=(64,192,256)
        path.sampler=BatchSampler(path.m,path.n,path.capmax,path.x.device,2,.95,.6,
                                 dynamic=True,dtype=path.x.dtype)
        samp=path.sampler
        samp.actual_m=path.active_m
        samp.seeds.copy_(torch.arange(path.m,device='cuda')+1270000)
        samp.pos.fill_(13)
        full=lambda:ref
        def execute(if_body):
            run(path,state,bad,if_body)
            samp.route.zero_()
            samp.execute(path._keys[path.capmax],path._values[path.capmax],
                         path.route==1,ref,full,if_body)
            samp.restore_direct_tokens()
        eager=lambda pred,body:body() if bool(pred.item()) else None
        execute(eager)
        self.assertEqual(samp.direct_done.tolist(),[True,False,True,True])
        self.assertEqual(int(path.packed_count.item()),144)
        self.assertEqual(int(path.rescue_capacity.item()),192)
        got=samp.token.clone()
        samp.native(ref)
        self.assertTrue(torch.equal(got,samp.token))
        # Old exact packet is not fabricated for completed rows.
        self.assertTrue(bool((path._keys[path.capmax][samp.direct_done]==path.n).all()))
        # A successful full candidate-sampler rescue must not overwrite
        # proven tokens with dummy-row native draws.
        samp.scaled.copy_(path._values[path.capmax])
        from vllm.v1.worker.gpu.sample.gumbel import apply_temperature
        apply_temperature(samp.scaled,samp.mapping,samp.temperature)
        samp.candidate_native(path._keys[path.capmax])
        self.assertEqual(int(samp.route.item()),1)
        samp.restore_direct_tokens()
        self.assertTrue(torch.equal(got,samp.token))
        g=torch.cuda.CUDAGraph()
        if not hasattr(g,'begin_capture_to_if_node'):
            self.skipTest('conditional CUDA graph unavailable')
        from lighthead.integration.graph_runtime.conditional import capture_if
        side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):execute(lambda pred,body:body())
        torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
        with torch.cuda.graph(g):execute(lambda pred,body:capture_if(g,pred,body))
        # Keep one uncertain row, independently vary its union cardinality.
        # A wide seed interval forces a Native retry even when it fits the
        # direct candidate capacity. The native values still match Stock.
        state['seed_lower'][1].fill_(-20000.)
        state['seed_upper'][1].fill_(20000.)
        for actual,forced,count,cap in ((4,False,4,64),(2,False,140,192),
                                        (2,True,4,0),(4,False,200,256),
                                        (1,False,4,0),(4,False,4,64)):
            path.active_m.fill_(actual);path.force.fill_(forced)
            state['terminal'][1].fill_(count)
            state['terminal_ids'][1,:count].copy_(torch.arange(count,device='cuda',dtype=torch.int32))
            state['mask'][1].zero_()
            state['mask'][1,:count].fill_(True)
            state['mask'][1].scatter_(0,state['seed'][1],True)
            g.replay()
            self.assertEqual(int(path.rescue_capacity.item()),cap)
            got=samp.token[:actual].clone()
            samp.native(ref)
            self.assertTrue(torch.equal(got,samp.token[:actual]))
            if forced:self.assertFalse(bool(samp.direct_done.any()))
            else:self.assertTrue(bool(samp.direct_done[0].item()))
            self.assertFalse(bool(samp.direct_done[actual:].any()))

    def test_early_exit_survives_direct_native_and_forced_stock(self):
        from .test_cuda_ordinary_direct import OrdinaryDirectGPU
        from lighthead.sampling.sampler import BatchSampler
        run,path,state,bad,ref=OrdinaryDirectGPU().fixture()
        path.direct_token=True;path.direct_rescue_caps=(64,192,256)
        samp=path.sampler=BatchSampler(path.m,path.n,path.capmax,path.x.device,2,.95,.6,
                                      dynamic=True,dtype=path.x.dtype)
        samp.actual_m=path.active_m
        samp.seeds.copy_(torch.arange(path.m,device='cuda')+1270000)
        samp.pos.fill_(13)
        samp.native(ref)
        expected=samp.token.clone()
        early=torch.tensor([True,False,False,True],device='cuda')
        state['early_tokens']=(early,expected)
        # Mirror the head's early-exit terminal list and seed-only mask.
        state['terminal'].masked_fill_(early,0)
        state['mask'][early]=False
        state['mask'].scatter_(1,state['seed'],True)
        eager=lambda pred,body:body() if bool(pred.item()) else None
        def execute(if_body):
            run(path,state,bad,if_body)
            samp.route.zero_()
            samp.execute(path._keys[path.capmax],path._values[path.capmax],
                         path.route==1,ref,lambda:ref,if_body)
            samp.restore_direct_tokens()
        execute(eager)
        self.assertTrue(torch.equal(samp.token,expected))
        self.assertTrue(bool(samp.direct_done[early].all()))
        self.assertEqual(int(path.packed_count.item()),144)
        self.assertTrue(bool((path._keys[path.capmax][early]==path.n).all()))
        # A later batch fault must not resurrect early tokens on stock.
        path.force.fill_(True);execute(eager)
        self.assertFalse(bool(samp.direct_done.any()))
        self.assertTrue(torch.equal(samp.token,expected))
        path.force.zero_()
        bad.fill_(1);execute(eager)
        self.assertFalse(bool(samp.direct_done.any()))
        self.assertTrue(torch.equal(samp.token,expected))


if __name__=='__main__':unittest.main()
