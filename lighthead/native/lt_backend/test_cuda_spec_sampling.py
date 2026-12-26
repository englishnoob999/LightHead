"""Check the stochastic target support contract on the installed vLLM GPU stack."""
import unittest
from types import SimpleNamespace
try:
    import torch
    CUDA=torch.cuda.is_available()
except ImportError:
    CUDA=False


@unittest.skipUnless(CUDA,'CUDA required')
class SpecSamplingGPU(unittest.TestCase):
    def test_compact_serving_path_constructor(self):
        from .serving_path import DynamicServingPath
        x=torch.zeros((2,256),device='cuda',dtype=torch.float16)
        head=SimpleNamespace(n=128,sample_k=2)
        p=DynamicServingPath(head,x,[8],2,'qualified','legacy',.95,.6,
            graph=False,greedy_logits=True,spec_sampling=True,spec_rowwise=True,
            spec_compact=True,spec_direct=True)
        self.assertTrue(p.spec_compact)
        self.assertEqual(p.n,128)
        self.assertEqual(p.spec_packet_keys.shape,(2,64))
        self.assertTrue(bool((p.spec_packet_keys==128).all()))

    def test_bf16_compact_serving_constructor_and_native_filter(self):
        from .serving_path import DynamicServingPath
        from .spec_sampling import validate_sampling_projection
        from .spec_compact_path import filter_dense
        x=torch.zeros((2,256),device='cuda',dtype=torch.bfloat16)
        head=SimpleNamespace(n=128,sample_k=2)
        p=DynamicServingPath(head,x,[8],2,'qualified','legacy',.95,.6,
            graph=False,greedy_logits=True,spec_sampling=True,spec_rowwise=True,
            spec_compact=True,spec_direct=True)
        self.assertTrue(p.spec_compact)
        self.assertFalse(p.spec_direct)
        self.assertEqual(p.spec_packet_raw.dtype,torch.bfloat16)
        raw=torch.full((2,128),-12.,device=x.device,dtype=x.dtype)
        raw[:,0]=3.;raw[:,1]=2.5
        sparse=torch.full_like(raw,-torch.inf);sparse[:,:2]=raw[:,:2]
        self.assertTrue(validate_sampling_projection(raw,sparse,2,support_only=True))
        self.assertTrue(torch.equal(filter_dense(raw,p.spec_k,p.spec_p,p.spec_temperature),
                                    filter_dense(sparse,p.spec_k,p.spec_p,p.spec_temperature)))

    def test_native_filter_capture_workspace_lifetime(self):
        from .spec_compact_path import filter_dense,native_filter_caches
        from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
        m,n=4,151936
        dev='cuda'
        gen=torch.Generator(device=dev).manual_seed(71)
        raw=torch.randn((m,n),device=dev,dtype=torch.float16,generator=gen)
        k=torch.full((m,),20,device=dev,dtype=torch.int32)
        p=torch.full((m,),.95,device=dev)
        temp=torch.full((m,),.6,device=dev)
        owner=SimpleNamespace(spec_filter_buffers={})
        side=torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            expected=filter_dense(raw,k,p,temp,owner=owner)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        if not owner.spec_filter_buffers:self.skipTest('no Python native filter scratch cache')
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual=filter_dense(raw,k,p,temp,owner=owner)
        # Mimic upstream caches being grown or reset after other M captures.
        # Retained old addresses must remain live even when cache entries go.
        addresses={t.data_ptr() for t in owner.spec_filter_buffers.values()}
        for cache in native_filter_caches(apply_top_k_top_p):
            if isinstance(cache,dict):cache.clear()
        more=raw.repeat(8,1)
        filter_dense(more,k.repeat(8),p.repeat(8),temp.repeat(8))
        torch.cuda.synchronize()
        self.assertTrue(addresses.issubset({t.data_ptr() for t in owner.spec_filter_buffers.values()}))
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(actual,expected))

    def test_native_cutoff_ties_compact_filter(self):
        from .spec_sampling import init_sampling,certify_support
        from .spec_compact_path import init_compact,_pack,filter_dense
        from lighthead.sampling.kernels import scatter
        import triton as tr
        dev='cuda';m,n,c=4,151936,128
        gen=torch.Generator(device=dev).manual_seed(919)
        z=torch.full((m,n),-20.,device=dev,dtype=torch.float16)
        values=torch.cat((torch.linspace(3.,1.5,19,device=dev),
                          torch.full((3,),1.4,device=dev))).half()
        for row in range(m):
            ids=torch.randperm(n,device=dev,generator=gen)[:22]
            z[row,ids]=values
        vals,keys=z.topk(c,dim=1);keys=keys.int()
        p=SimpleNamespace(m=m,n=n,active_caps=[c],spec_direct=False,
            force=torch.zeros((),device=dev,dtype=torch.bool))
        init_sampling(p,z[:,:1],20)
        init_compact(p,z[:,:1])
        print('native top-k tie policy:',p.spec_native_ties)
        for prob in (1.,.95):
            p.spec_p.fill_(prob)
            certify_support(p,keys,vals,torch.zeros(1,device=dev,dtype=torch.int32),c)
            q=p.spec_packet_cap
            _pack[(m,)](keys,vals,p.spec_scaled[c],p.spec_k_threshold,p.spec_threshold,
                p.spec_k_tie_limit,p.spec_good,p.spec_packet_keys,p.spec_packet_raw,
                p.spec_packet_scaled,p.spec_packet_good,n,c,tr.next_power_of_2(c),
                q,tr.next_power_of_2(q),num_warps=4)
            compact=torch.full((m,n),-torch.inf,device=dev)
            scatter[(tr.cdiv(q,128),m)](p.spec_packet_keys,p.spec_packet_scaled,compact,n,q,128,num_warps=4)
            stock=filter_dense(z,p.spec_k,p.spec_p,p.spec_temperature)
            good=p.spec_packet_good
            if p.spec_native_ties==2:
                self.assertFalse(bool(good.any()))
                continue
            if prob==1.:
                self.assertTrue(bool(good.all()))
                expected_count=20 if p.spec_native_ties==1 else 22
                self.assertEqual(torch.isfinite(compact).sum(1).tolist(),[expected_count]*m)
            # A split top-p cutoff tie may correctly take native fallback.
            self.assertTrue(torch.equal(compact[good],stock[good]))

    def test_candidate_only_native_sampler_rescue(self):
        from .spec_sampling import init_sampling,certify_support
        from .spec_compact_path import init_compact,claim_compact,materialize,filter_dense,native_row_results
        from .spec_sampler_rescue import finish_sampler
        from lighthead.integration.graph_runtime.conditional import capture_if
        dev='cuda';m,n,c=4,151936,64
        gen=torch.Generator(device=dev).manual_seed(759)
        raw=torch.full((m,n),-20.,device=dev,dtype=torch.float16)
        keys=torch.stack([torch.randperm(n,device=dev,generator=gen)[:c] for _ in range(m)])
        # 22 entries tied around K=20 cutoff; all ties must survive packing.
        vals=torch.cat((torch.linspace(4.,2.,19,device=dev),torch.full((3,),1.9,device=dev),
                        torch.linspace(1.,-5.,c-22,device=dev))).half().expand(m,c).contiguous()
        # Non-tied rows must be rescued even on an unrecognized native
        # cutoff tie policy. The tied row may require a dense projection.
        vals[1:]=torch.linspace(4.,-5.,c,device=dev).half()
        raw.scatter_(1,keys,vals)
        keys=keys.int()
        p=SimpleNamespace(x=raw[:,:1],m=m,n=n,active_caps=[c],spec_direct=False,fp64=False,
            force=torch.zeros((),device=dev,dtype=torch.bool),
            spec_actual_m=torch.full((),m,device=dev,dtype=torch.int32),y=raw.clone())
        init_sampling(p,p.x,20)
        init_compact(p,p.x)
        p.spec_next_draft.copy_(keys[:,0])
        p.spec_next_draft[1]=-1
        p.spec_force_sampler[0]=True
        # Last row simulates malformed head; it must never use candidate rescue.
        head_good=torch.tensor([True,True,True,False],device=dev)
        bad=torch.zeros(1,device=dev,dtype=torch.int32)
        expected=torch.full((m,),c,device=dev,dtype=torch.int32)
        def execute(if_body):
            p.spec_packet_available.zero_()
            p.spec_packet_filtered.zero_()
            done=torch.zeros(m,device=dev,dtype=torch.bool)
            certify_support(p,keys,vals,bad,c,head_good=head_good,expected_count=expected)
            # Model an inconclusive top-p certificate on a known-complete
            # raw head row, independently of the compact acceptance proof.
            p.spec_reason[1:2].fill_(1)
            p.spec_good[1:2].zero_()
            claim_compact(p,keys,vals,c,done)
            # Simulate rejection-only uncertainty on row 2, when its filter
            # was certified. The raw native-filter route is used on rows 0/1.
            done[2:3].zero_()
            finish_sampler(p,if_body,done)
            p.spec_done=done
        side=torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):execute(lambda pred,body:body())
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):execute(lambda pred,body:capture_if(g,pred,body))
        for prob in (1.,.95):
            p.spec_p.fill_(prob)
            p.spec_sampler_rescue_count.zero_()
            g.replay()
            self.assertEqual(p.spec_done.tolist()[1:],[True,True,False])
            self.assertEqual(p.spec_sampler_rescue_count.item(),2+int(p.spec_done[0]))
            stock=filter_dense(raw,p.spec_k,p.spec_p,p.spec_temperature)
            from .spec_compact_path import materialize_filtered
            actual=materialize_filtered(p,filter_dense(materialize(p),p.spec_k,p.spec_p,p.spec_temperature))
            self.assertTrue(torch.equal(actual,stock))
            a,t=native_row_results(raw,p.spec_k,p.spec_p,p.spec_temperature,
                p.spec_next_draft,p.spec_seeds,p.spec_positions,p.fp64)
            self.assertTrue(torch.equal(p.spec_accept[p.spec_done],a[p.spec_done]))
            selected=p.spec_done&~a
            self.assertTrue(torch.equal(p.spec_token[selected],t[selected]))
        # Replay with malformed candidate cardinality on a previously
        # rescued row: stale packets must not claim it.
        expected[0]=c-1
        p.spec_sampler_rescue_count.zero_()
        g.replay()
        self.assertFalse(bool(p.spec_done[0]))
        self.assertEqual(p.spec_sampler_rescue_count.item(),2)

    def test_candidate_rescue_rejects_unstable_cutoff_ties(self):
        from .spec_sampler_rescue import _commit
        dev='cuda';n=8;c=4
        ids=torch.zeros(1,device=dev,dtype=torch.long)
        count=torch.ones((),device=dev,dtype=torch.int32)
        keys=torch.tensor([[0,1,2,3]],device=dev,dtype=torch.int32)
        pre=torch.tensor([[4.,3.,3.,1.]],device=dev)
        filtered=torch.full((1,n),-torch.inf,device=dev)
        filtered[0,:2]=pre[0,:2]
        use_cert=torch.zeros(1,device=dev,dtype=torch.bool)
        k=torch.full((1,),2,device=dev,dtype=torch.int32)
        packet=torch.empty_like(pre)
        done=torch.zeros(1,device=dev,dtype=torch.bool)
        counter=torch.zeros(1,device=dev,dtype=torch.int64)
        def check(policy,expected):
            done.zero_();counter.zero_()
            _commit[(1,)](ids,count,keys,pre,filtered,use_cert,k,packet,done,counter,
                           n,c,c,policy,num_warps=4)
            self.assertEqual(bool(done.item()),expected)
            self.assertEqual(counter.item(),int(expected))
        check(0,False)  # PyTorch unstable split tie
        check(2,False)  # unrecognized tie policy
        check(1,True)   # exact-K, lower original ID wins
        filtered[0,1]=-torch.inf;filtered[0,2]=3.
        check(1,False)
        filtered[0,1]=3.;filtered[0,2]=3.
        check(0,True)   # no tie split
        filtered[0,2]=3.01
        check(0,False)  # a changed retained value is not a certificate

    def test_spec_graph_timing_events(self):
        from lighthead.integration.vllm.spec_timing import SpecGraphTiming
        timer=SpecGraphTiming()
        x=torch.ones((1024,),device='cuda')
        def execute():
            timer.mark('start')
            x.add_(1);timer.mark('screen')
            x.mul_(2);timer.mark('direct')
            x.add_(1);timer.mark('native')
            x.add_(1);timer.mark('sampler')
            x.mul_(.5);timer.mark('dense')
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):execute()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):execute()
        graph.replay()
        torch.cuda.synchronize()
        spans=timer.spans()
        self.assertEqual(set(spans),{'screen_us','direct_us','native_union_us','sampler_rescue_us','dense_rescue_us','graph_us'})
        self.assertTrue(all(v>=0 for v in spans.values()))
        self.assertAlmostEqual(spans['graph_us'],sum(v for k,v in spans.items() if k!='graph_us'),delta=2.)

    def test_candidate_certificate_and_native_filter(self):
        from .spec_sampling import init_sampling,certify_support,validate_sampling_projection,stage_sampling
        m,n,c=2,128,8
        dev='cuda'
        x=torch.empty((m,256),device=dev,dtype=torch.float16)
        p=SimpleNamespace(m=m,n=n,active_caps=[c],force=torch.zeros((),device=dev,dtype=torch.bool))
        init_sampling(p,x,2)
        # Explicit request-state mapping, including a repeated request's verification row.
        mapping=torch.tensor([1,1],device=dev,dtype=torch.int32)
        stage_sampling(p,m,mapping,torch.tensor([1,2],device=dev,dtype=torch.int32),
            torch.tensor([.8,.95],device=dev),torch.tensor([.7,.6],device=dev))
        self.assertEqual(p.spec_k.tolist(),[2,2])
        keys=torch.full((m,c),n,device=dev,dtype=torch.int32)
        vals=torch.full((m,c),-torch.inf,device=dev,dtype=torch.float16)
        keys[:,:2]=torch.tensor([[3,7],[2,6]],device=dev,dtype=torch.int32)
        vals[:,:2]=torch.tensor([[8.,1.],[8.,1.]],device=dev,dtype=torch.float16)
        bad=torch.zeros(1,device=dev,dtype=torch.int32)
        certify_support(p,keys,vals,bad,c)
        self.assertEqual(int(bad.item()),0)
        stock=torch.full((m,n),-4.,device=dev,dtype=torch.float16)
        stock.scatter_(1,keys[:,:2].long(),vals[:,:2])
        sparse=torch.full_like(stock,-torch.inf)
        sparse.scatter_(1,keys[:,:2].long(),vals[:,:2])
        self.assertTrue(validate_sampling_projection(stock,sparse,2))
        # Omitting the native kth token cannot pass.
        sparse[0,7]=-torch.inf
        self.assertFalse(validate_sampling_projection(stock,sparse,2))

    def test_rowwise_rescue_graph(self):
        self._rowwise_rescue_graph(False)

    def test_compact_rescue_graph(self):
        self._rowwise_rescue_graph(True)

    def test_multi_dense_rescue_planner_graph_128(self):
        from .spec_row_rescue import _plan_dense_multi
        from .dense_rescue_policy import selected_bucket
        m,qs=128,(4,8,16,32)
        dev='cuda'
        done=torch.ones(m,device=dev,dtype=torch.bool)
        force=torch.zeros((),device=dev,dtype=torch.bool)
        ids=torch.zeros(qs[-1],device=dev,dtype=torch.long)
        count=torch.zeros((),device=dev,dtype=torch.int32)
        flags=torch.empty(len(qs),device=dev,dtype=torch.bool)
        full=torch.empty((),device=dev,dtype=torch.bool)
        route=torch.zeros((),device=dev,dtype=torch.int32)
        routes=torch.zeros(7,device=dev,dtype=torch.int64)
        actual=torch.full((),m,device=dev,dtype=torch.int32)
        def run():
            _plan_dense_multi[(1,)](done,force,ids,count,flags,full,route,routes,actual,m,qs,qs[-1],m,num_warps=1)
        run()
        torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):run()
        for real,failed,forced in ((128,0,False),(128,1,False),(128,5,False),
                (128,9,False),(128,17,False),(128,33,False),(128,5,True),
                (75,8,False),(75,0,False),(128,3,False)):
            actual.fill_(real);force.fill_(forced);routes.zero_()
            # Padded rows are intentionally failed: never count them.
            done.zero_();done[:real].fill_(True)
            fail=list(range(0,failed*2,2))
            if fail:done.index_fill_(0,torch.tensor(fail,device=dev),False)
            graph.replay()
            q=selected_bucket(failed,forced,m,qs)
            self.assertEqual(int(count.item()),failed)
            self.assertEqual(flags.tolist(),[q==b for b in qs])
            self.assertEqual(bool(full.item()),q==m)
            self.assertEqual(route.item(),0 if q==m else 2 if q else 1)
            self.assertEqual(routes[3:].tolist(),[real-failed,failed if q in qs else 0,failed if q==m else 0,q])
            if q in qs:self.assertEqual(ids[:failed].tolist(),fail)

    def test_multi_dense_rescue_graph(self):
        for compact in (False,True):
            with self.subTest(compact=compact):
                self._rowwise_rescue_graph(compact,multi=True)

    def _rowwise_rescue_graph(self,compact,multi=False):

        import torch.nn.functional as F
        from lighthead.integration.graph_runtime.conditional import capture_if
        from .spec_row_rescue import execute_rowwise_sampling,qualify_rescue_size
        from .spec_sampling import init_sampling,validate_sampling_projection,topk_equivalent
        m,n,d,c=4,32,256,4
        dev='cuda'
        x=torch.zeros((m,d),device=dev,dtype=torch.float16)
        x[:,:m]=torch.eye(m,device=dev,dtype=x.dtype)
        w=torch.full((n,d),-4.,device=dev,dtype=x.dtype)
        keys=torch.arange(2*m,device=dev).reshape(m,2)
        for row in range(m):
            w[keys[row],row]=torch.tensor([8.,1.],device=dev,dtype=x.dtype)
        stock=F.linear(x,w)
        # Candidate union overflows C=4, but two groups of two rows fit.
        mask=torch.zeros((m,n),device=dev,dtype=torch.bool)
        mask.scatter_(1,keys,True)
        counts=torch.full((m,),2,device=dev,dtype=torch.int32)
        row_bad=torch.zeros_like(counts)
        def gather(ids,count,cap,bad):
            # Clamp padding regardless of warmup branch selection.
            safe=ids.long().clamp(0,n-1)
            return w.index_select(0,safe)
        p=SimpleNamespace(x=x,m=m,n=n,d=d,capmax=c,active_caps=[c],
            force=torch.zeros((),device=dev,dtype=torch.bool),
            spec_force_rows=torch.zeros(m,device=dev,dtype=torch.bool),
            spec_rescue_q=1,spec_rescue_qs=(1,2) if multi else (),spec_actual_m=torch.full((),m,device=dev,dtype=torch.int32),policy='qualified',head=SimpleNamespace(w=w,native_linear=F.linear),
            gather=gather,enabled=torch.ones(1,device=dev,dtype=torch.bool),
            y=torch.empty((m,n),device=dev,dtype=x.dtype),
            route=torch.zeros((),device=dev,dtype=torch.int32),
            route_counts=torch.zeros(7,device=dev,dtype=torch.int64),
            used_capacity=torch.zeros(m,device=dev,dtype=torch.int32),
            _keys={c:torch.empty((m,c),device=dev,dtype=torch.int32)},
            _values={c:torch.empty((m,c),device=dev,dtype=x.dtype)})
        init_sampling(p,x,2)
        if compact:
            from .spec_compact_path import init_compact,materialize,check_results
            p.spec_compact=True;p.spec_direct=False;p.fp64=False
            init_compact(p,x)
            p.spec_next_draft.copy_(keys[:,0])
            p.spec_next_draft[::2]=-1
        state=dict(mask=mask,counts=counts,bad=row_bad)
        def execute(if_body):
            # Real screening produces fresh row flags each time.
            row_bad.zero_()
            execute_rowwise_sampling(p,if_body,state)
        graph=torch.cuda.CUDAGraph()
        side=torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            execute(lambda pred,body:body())
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            execute(lambda pred,body:capture_if(graph,pred,body))

        def check(force_rows,force,expected_route,expected_counts):
            p.spec_force_rows.copy_(torch.tensor(force_rows,device=dev))
            p.force.fill_(force)
            p.route_counts.zero_()
            graph.replay()
            self.assertEqual(p.route.item(),expected_route)
            self.assertEqual(p.route_counts[3:].tolist(),expected_counts)
            actual=materialize(p) if compact else p.y
            self.assertTrue(validate_sampling_projection(stock,actual,2,support_only=True))
            if compact:self.assertTrue(check_results(p,stock))
            for row in range(m):
                expected=stock[row].clone()
                if not (force or force_rows[row]):
                    expected.masked_fill_(~mask[row],-torch.inf)
                self.assertTrue(torch.equal(actual[row],expected))
        check([False]*m,False,1,[4,0,0,0])
        check([False,True,False,False],False,2,[3,1,0,1])
        if multi:
            check([True,False,True,False],False,2,[2,2,0,2])
            check([True,True,True,False],False,0,[1,0,3,4])
        else:check([True,False,True,False],False,0,[2,0,2,4])
        check([False]*m,True,0,[0,0,4,4])
        check([False]*m,False,1,[4,0,0,0])
        if compact:
            # Deliberately reject only the sampler certificate. The raw
            # packet must survive both Native union groups, not reread W.
            p.spec_force_sampler[1]=True
            p.spec_sampler_rescue_count.zero_()
            check([False]*m,False,1,[4,0,0,0])
            self.assertEqual(p.spec_sampler_rescue_count.item(),1)
            # Mix genuine head fallback and sampler-only fallback.
            p.spec_sampler_rescue_count.zero_()
            check([False,False,True,False],False,2,[3,1,0,1])
            self.assertEqual(p.spec_sampler_rescue_count.item(),1)
            # Disabling this rescue restores the ordinary compact path.
            p.spec_sampler_rescue_enabled.zero_()
            p.spec_sampler_rescue_count.zero_()
            check([False]*m,False,1,[4,0,0,0])
            self.assertEqual(p.spec_sampler_rescue_count.item(),0)
            p.spec_sampler_rescue_enabled.fill_(True)
            p.spec_force_sampler.zero_()
        p.spec_actual_m.fill_(2)
        p.spec_force_rows.copy_(torch.tensor([False,True,True,True],device=dev))
        p.route_counts.zero_()
        graph.replay()
        self.assertEqual(p.route.item(),2)
        self.assertEqual(p.route_counts[3:].tolist(),[1,1,0,1])
        actual=materialize(p) if compact else p.y
        self.assertTrue(validate_sampling_projection(stock[:2],actual[:2],2,support_only=True))
        if compact:
            # The reference must use the real M, not padded Q. Below-cutoff
            # native rounding differences may be ignored but any changed
            # retained value or cutoff tie must still fail.
            self.assertTrue(check_results(p,stock[:2]))
            reference=stock[:2].clone()
            reference[0,20]=-5.
            self.assertTrue(check_results(p,reference))
            reference[0,20]=9.
            self.assertFalse(check_results(p,reference))
        self.assertGreater(qualify_rescue_size(lambda z:F.linear(z,w),(x,),2),0)
        other=stock.clone()
        other[0,20]=-5.
        self.assertTrue(topk_equivalent(stock,other,2))
        other[0,20]=9.
        self.assertFalse(topk_equivalent(stock,other,2))

if __name__=='__main__':unittest.main()
