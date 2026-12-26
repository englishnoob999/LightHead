"""Packet proof and CPU/CUDA replay checks for sharded stochastic targets."""
import itertools
from collections import Counter
from types import SimpleNamespace as NS
from unittest.mock import Mock
import unittest

try:
    import torch
except ImportError:
    torch=None

from .speculative_sampling import pack_candidates,merge_candidates,DistributedStochasticProjection,DistributedCompactOutput


class BF16MTPCoverage(unittest.TestCase):
    def test_stock_bypass_in_denominator(self):
        from .speculative import record_bf16_mtp_route
        c=Counter()
        # Non-printing rank avoids a diagnostic side effect in CPU test.
        for m,device in ((3,True),(19,False),(24,True),(21,False)):
            record_bf16_mtp_route(c,m,device,1)
        self.assertEqual(c['bf16_mtp_steps'],4)
        self.assertEqual(c['bf16_mtp_rows'],67)
        self.assertEqual(c['bf16_mtp_device_steps'],2)
        self.assertEqual(c['bf16_mtp_device_rows'],27)
        self.assertEqual(c['bf16_mtp_stock_rows'],40)


class TopKUnionProof(unittest.TestCase):
    def test_exhaustive_cutoff_ties(self):
        # All 3^6 score assignments, including ties and uneven shards.
        for values in itertools.product((-1,0,1),repeat=6):
            for k in (1,2):
                cutoff=sorted(values,reverse=True)[k-1]
                expected={i for i,v in enumerate(values) if v>=cutoff}
                union=set()
                for start,end in ((0,4),(4,6)):
                    local_cutoff=sorted(values[start:end],reverse=True)[k-1]
                    union.update(i for i in range(start,end) if values[i]>=local_cutoff)
                self.assertTrue(expected<=union)


    def test_shared_lower_bound_and_seed_packet_contains_all_global_ties(self):
        # All 3^6 raw assignments, all 2-of-3 seed sets on each shard,
        # both K=1 and K=2, and a deliberately loose seed lower bound.
        for values in itertools.product((-1,0,1),repeat=6):
            for k in (1,2):
                kth=sorted(values,reverse=True)[k-1]
                expected={i for i,z in enumerate(values) if z>=kth}
                for sa in itertools.combinations(range(3),2):
                    for sb in itertools.combinations(range(3,6),2):
                        seeds=(sa,sb)
                        local=[sorted((values[i]-.25 for i in ss),reverse=True)[k-1] for ss in seeds]
                        shared=max(local)
                        self.assertLessEqual(shared,kth)
                        packet=set()
                        for r,ss in enumerate(seeds):
                            # Seeds retain >=K entries even when ALL true
                            # local nonseed top-k are below the shared bound.
                            retained=[i for i in range(3*r,3*r+3) if i in ss or values[i]+.25>=shared]
                            self.assertGreaterEqual(len(retained),k)
                            cut=sorted((values[i] for i in retained),reverse=True)[k-1]
                            packet.update(i for i in retained if values[i]>=cut)
                        self.assertTrue(expected<=packet)


@unittest.skipUnless(torch is not None,'requires PyTorch')
class StochasticPackets(unittest.TestCase):
    def inputs(self, device):
        logits=torch.tensor([[3.,3.,2.,1.,0.,-1.,6.,5.,4.,3.],
                             [-0.,0.,-1.,-2.,-3.,-4.,-0.,0.,-1.,-2.],
                             [1.,0.,-1.,-2.,-3.,-4.,10.,10.,9.,8.]],device=device,dtype=torch.float16)
        pairs=[]
        for start,stop in ((0,6),(6,10)):
            n=stop-start
            order=torch.arange(n-1,-1,-1,device=device)
            keys=torch.cat((order,torch.full((6-n,),n,device=device))).int().expand(3,-1).contiguous()
            values=torch.cat((logits[:,start:stop][:,order].float(),torch.full((3,6-n),-torch.inf,device=device)),dim=1)
            pairs.append((keys,values,n,start))
        return logits,pairs

    def check_support(self,reference,sparse,k):
        self.assertIsNotNone(sparse)
        cutoff=reference.topk(k,dim=1).values[:,-1:]
        expected=reference>=cutoff
        kept=sparse>=sparse.topk(k,dim=1).values[:,-1:]
        self.assertTrue(torch.equal(expected,kept))
        self.assertTrue(torch.equal(reference[expected].view(torch.int16),sparse[expected].view(torch.int16)))

    def packets(self, device):
        reference,pairs=self.inputs(device)
        route=torch.ones((),device=device,dtype=torch.int32)
        packets=[pack_candidates(keys,vals,route,n,start,10,2,4) for keys,vals,n,start in pairs]
        return reference,packets

    def test_uneven_shards_ties_bits_and_corruption(self):
        reference,packets=self.packets('cpu')
        packet=torch.cat(packets,dim=1)
        self.check_support(reference,merge_candidates(packet,10,6,2,2,4),2)
        for bad in (-1,0,2):
            broken=packet.clone();broken[0,5]=bad
            self.assertIsNone(merge_candidates(broken,10,6,2,2,4))
        broken=packet.clone();broken[0,6]=packet[0,1] # wrong peer shard
        self.assertIsNone(merge_candidates(broken,10,6,2,2,4))
        broken=packet.clone();broken[0,2]=packet[0,1] # duplicate token
        self.assertIsNone(merge_candidates(broken,10,6,2,2,4))

    def bf16_packets(self, device):
        # Values outside FP16 range and sub-FP16 magnitudes catch accidental
        # conversion or decoding as half. Include original signed-zero bits.
        ref=torch.tensor([[2.**20,2.**19,2.**-40,0.,-0.,-2.,2.**18,2.**17,1.,0.],
                          [2.**-40,-0.,-1.,-2.,-3.,-4.,-0.,0.,-1.,-2.]],device=device,dtype=torch.bfloat16)
        route=torch.ones((),device=device,dtype=torch.int32)
        packets=[]
        for start,end in ((0,6),(6,10)):
            n=end-start
            ids=torch.arange(n,device=device,dtype=torch.int32).expand(2,-1).contiguous()
            packets.append(pack_candidates(ids,ref[:,start:end].contiguous().float(),route,n,start,10,2,4,dtype=torch.bfloat16))
        return ref,torch.cat(packets,1)

    def test_bf16_wire_roundtrip_cpu(self):
        ref,packet=self.bf16_packets('cpu')
        self.check_support(ref,merge_candidates(packet,10,6,2,2,4,dtype=torch.bfloat16),2)
        self.assertEqual((packet[0,3]&65535).item(),0xff80) # BF16 -inf padding
        self.assertIsNone(merge_candidates(packet,10,6,2,2,4)) # FP16 decoder rejects wrong pad/values
        broken=packet.clone();broken[0,5]=0
        self.assertIsNone(merge_candidates(broken,10,6,2,2,4,dtype=torch.bfloat16))

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(),'requires CUDA')
    def test_bf16_wire_roundtrip_cuda(self):
        ref,packet=self.bf16_packets('cuda')
        self.check_support(ref,merge_candidates(packet,10,6,2,2,4,dtype=torch.bfloat16),2)
        self.assertEqual((packet[0,3]&65535).item(),0xff80)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(),'requires CUDA')
    def test_bf16_compact_and_dense_rescue_packet(self):
        try:
            from .speculative_compact import PacketVerifier
            from .speculative_local import _finish_dense_packet
            import triton as tr
        except ImportError as exc:self.skipTest(str(exc))
        m,n,k,w=8,1024,20,64;stride=n//2;dev='cuda'
        ref=torch.full((m,n),-20.,device=dev,dtype=torch.bfloat16)
        # Unique top scores around zero, representable exactly in BF16.
        ref[:,:80]=torch.arange(80,device=dev,dtype=torch.float32).div(8).sub(8)
        ref[:,stride:stride+80]=torch.arange(80,device=dev,dtype=torch.float32).div(8).sub(7.9375)
        ids=torch.arange(stride,device=dev,dtype=torch.int32).expand(m,-1).contiguous()
        route=torch.ones((),device=dev,dtype=torch.int32)
        parts=[pack_candidates(ids,ref[:,r*stride:(r+1)*stride].float().contiguous(),route,stride,r*stride,n,k,w,dtype=ref.dtype) for r in range(2)]
        # Force native local dense rescue packer on the same vocabulary shard.
        values,keys=ref[:,:stride].topk(w+1,dim=1)
        recovered=torch.zeros_like(parts[0]);rows=torch.arange(m,device=dev,dtype=torch.int64)
        count=torch.full((),m,device=dev,dtype=torch.int32)
        good=torch.ones(m,device=dev,dtype=torch.bool);flag=torch.ones((),device=dev,dtype=torch.bool)
        _finish_dense_packet[(m,)](keys,values,good,rows,count,flag,recovered,stride,0,n,k,w,w+1,tr.next_power_of_2(w+1),BF16=True,num_warps=4)
        self.assertTrue(torch.equal(parts[0],recovered))
        packet=torch.cat([recovered,parts[1]],1)
        self.check_support(ref,merge_candidates(packet,n,stride,2,k,w,dtype=ref.dtype),k)
        v=PacketVerifier(m,n,stride,2,k,w,ref.device,False,dtype=ref.dtype)
        self.assertTrue(v.qualify(packet,ref),v.qualification_issue)
        self.assertFalse(v.qualify(packet,ref.half()))
        self.assertEqual(v.qualification_issue,'wire/reference dtype mismatch')

    def test_tie_overflow_and_bad_route(self):
        keys=torch.arange(6,dtype=torch.int32)[None,:]
        vals=torch.zeros((1,6))
        left=pack_candidates(keys,vals,torch.ones((),dtype=torch.int32),6,0,12,2,4)
        right=pack_candidates(keys,vals,torch.zeros((),dtype=torch.int32),6,6,12,2,4)
        self.assertEqual(left[0,0].item(),0)
        self.assertEqual(right[0,0].item(),0)
        self.assertIsNone(merge_candidates(torch.cat((left,right),1),12,6,2,2,4))
        vals[0,0]=float('nan')
        left=pack_candidates(keys,vals,torch.ones((),dtype=torch.int32),6,0,12,2,4)
        self.assertEqual(left[0,0].item(),0)

    def test_collective_sentinel_and_native_fallback(self):
        reference,packets=self.packets('cpu')
        x=torch.zeros((3,8),dtype=torch.float16)
        path=NS(x=x,m=3,rank=1,spec_wire_cap=4,run=Mock(return_value=packets[0]))
        gather=Mock(side_effect=lambda p,**kw:torch.cat((p,packets[1]),1))
        projection=DistributedStochasticProjection({3:path},None,Counter(),gather,10,6,2,NS(draft_logits=None),2)
        # CPU fixture: execute the snapshot callback on an already-host tensor.
        # The separate queue test verifies real asynchronous callback ordering.
        def host_snapshot(values,callback):
            callback(values.tolist());return True
        projection.spec_diag.submit=host_snapshot
        self.check_support(reference,projection.project(x),2)
        self.assertIsNone(projection.project(None,rows=3))
        self.assertTrue((gather.call_args.args[0]==-1).all())
        self.assertEqual(projection.counts['spec_sampling_accelerated_rows'],3)
        self.assertEqual(projection.counts['spec_sampling_fallback_rows'],3)
        self.assertEqual(projection.counts['spec_sampling_m3_rank0_invalid_sender_rows'],3)
        self.assertEqual(projection.counts['spec_sampling_m3_rank1_invalid_sender_rows'],0)


    def test_compact_result_and_native_routing(self):
        reference,packets=self.packets('cpu')
        x=torch.zeros((3,8),dtype=torch.float16)
        path=NS(x=x,m=3,rank=1,spec_wire_cap=4,run=Mock(return_value=packets[0]))
        gather=Mock(side_effect=lambda p,**kw:torch.cat((p,packets[1]),1))
        v=NS(replay=Mock(side_effect=[(1,2,1),(2,0,0),(0,0,0)]))
        count=Counter()
        proj=DistributedStochasticProjection({3:path},None,count,gather,10,6,2,NS(draft_logits=None),2,
            verifiers={3:v},compact_dispatch={3})
        out=proj.project(x,runner=NS(),batch=NS())
        self.assertIsInstance(out,DistributedCompactOutput)
        self.assertIs(out.verifier,v)
        self.check_support(reference,proj.project(x,runner=NS(),batch=NS()),2)
        # A compact status=0 is not authoritative: independently validate
        # complete bytes and preserve native rejection on the sparse packet.
        self.check_support(reference,proj.project(x,runner=NS(),batch=NS()),2)
        self.assertEqual(count['spec_sampling_compact_rows'],2)
        self.assertEqual(count['spec_sampling_sampler_rescue_rows'],1)
        self.assertEqual(count['spec_sampling_native_rows'],6)
        self.assertEqual(count['spec_sampling_fallback_rows'],0)
        self.assertEqual(count['spec_sampling_m3_compact_rejected_valid_packet_rows'],3)
        self.assertEqual(count['spec_sampling_attempted_rows'],9)

    def test_global_cutoff_graph_replays_on_local_bypass(self):
        reference,packets=self.packets('cpu')
        x=torch.zeros((3,8),dtype=torch.float16)
        path=NS(x=x,m=3,rank=1,spec_wire_cap=4,global_threshold=True,
                spec_actual_m=torch.tensor(3),force=torch.tensor(False),
                y=packets[0].clone())
        def replay():
            path.y.copy_(torch.full_like(packets[0],-1) if bool(path.force) else packets[0])
        path.graph=NS(replay=Mock(side_effect=replay))
        def run(h):
            path.graph.replay();return path.y
        path.run=Mock(side_effect=run)
        gather=Mock(side_effect=lambda p,**kw:torch.cat((p,packets[1]),1))
        proj=DistributedStochasticProjection({3:path},None,Counter(),gather,10,6,2,NS(draft_logits=None),2)
        self.assertIsNone(proj.project(None,rows=3))
        self.assertTrue(bool(path.force))
        path.graph.replay.assert_called_once()
        self.check_support(reference,proj.project(x),2)
        self.assertFalse(bool(path.force))
        self.assertEqual(path.graph.replay.call_count,2)
        self.assertEqual(proj.counts['spec_global_steps'],2)

    def test_device_route_never_requests_host_readback(self):
        reference,packets=self.packets('cpu')
        x=torch.zeros((3,8),dtype=torch.float16)
        path=NS(x=x,m=3,rank=1,spec_wire_cap=4,run=Mock(return_value=packets[0]))
        gather=Mock(side_effect=lambda p,**kw:torch.cat((p,packets[1]),1))
        v=NS(replay=Mock(return_value=None))
        recovery=NS(replay=Mock())
        proj=DistributedStochasticProjection({3:path},None,Counter(),gather,10,6,2,NS(draft_logits=None),2,
            verifiers={3:v},compact_dispatch={3},device_fallbacks={3:recovery},device_stats=torch.zeros(6))
        import os
        from unittest.mock import patch
        with patch.dict(os.environ,{'LIGHTHEAD_SPEC_TARGET_SHADOW':'0'}):
            out=proj.project(x,runner=NS(),batch=NS(),device=True)
        self.assertIs(out.verifier,v)
        self.assertIs(out.device_fallback,recovery)
        self.assertIsNone(out.status)
        self.assertEqual(v.replay.call_args.kwargs,{'wait':False})
        recovery.replay.assert_called_once()
        gather.assert_called_once()
        self.assertEqual(proj.counts['spec_device_steps'],1)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(),'requires CUDA')
    def test_cuda_large_m_local_dense_bucket_and_full_rescue(self):
        import triton as tr
        from .speculative_local import _plan_dense_buckets,_plan_full,_finish_dense_packet
        from lighthead.integration.graph_runtime.conditional import capture_if
        dev='cuda';m=64;n=96;w=64;k=20;qs=(4,8,16,32)
        dev='cuda'
        logits=torch.arange(n,device=dev,dtype=torch.float16)[None,:].repeat(m,1)
        keys=torch.arange(n,device=dev,dtype=torch.int32)[None,:].expand(m,-1).contiguous()
        route=torch.ones((),device=dev,dtype=torch.int32)
        expected=pack_candidates(keys,logits.float(),route,n,0,n,k,w)
        # Make one actual row's cutoff exceed the wire capacity. Rescue must
        # leave its sentinel in place (never truncate equal cutoff logits).
        logits[-1].zero_()
        packet=expected.clone()
        rows=torch.empty(m,device=dev,dtype=torch.int64)
        original=torch.arange(m,device=dev,dtype=torch.int64)
        count=torch.empty((),device=dev,dtype=torch.int32)
        actual=torch.full((),m,device=dev,dtype=torch.int32)
        force=torch.zeros((),device=dev,dtype=torch.bool)
        flags=torch.empty(len(qs),device=dev,dtype=torch.bool)
        full=torch.empty((),device=dev,dtype=torch.bool)
        last=torch.zeros(3,device=dev,dtype=torch.int32)
        def execute(if_body):
            _plan_dense_buckets[(1,)](packet,force,rows,count,flags,actual,None,last,m,w,qs,m,num_warps=1)
            for j,q in enumerate(qs):
                def body(j=j,q=q):
                    vals,idx=logits[rows[:q]].topk(w+1,dim=1)
                    finite=torch.ones(q,device=dev,dtype=torch.bool)
                    _finish_dense_packet[(q,)](idx,vals,finite,rows,count,flags[j],packet,n,0,n,k,w,w+1,tr.next_power_of_2(w+1),num_warps=4)
                if_body(flags[j],body)
            _plan_full[(1,)](packet,force,actual,full,count,None,last,m,w,3+len(qs),m,num_warps=1)
            def body():
                vals,idx=logits.topk(w+1,dim=1)
                finite=torch.ones(m,device=dev,dtype=torch.bool)
                _finish_dense_packet[(m,)](idx,vals,finite,original,count,full,packet,n,0,n,k,w,w+1,tr.next_power_of_2(w+1),num_warps=4)
            if_body(full,body)
        side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):execute(lambda f,b:b())
        torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):execute(lambda f,b:capture_if(g,f,b))
        for missing,bucket in ((0,0),(1,4),(7,8),(15,16),(31,32),(40,0)):
            packet.copy_(expected);packet[:missing,0].zero_()
            g.replay()
            self.assertTrue(torch.equal(packet,expected))
            self.assertEqual(last.tolist(),[missing,bucket,missing if missing>32 else 0])
        packet.copy_(expected);packet[-1,0].zero_()
        g.replay()
        self.assertEqual(packet[-1,0].item(),0)
        self.assertTrue(torch.equal(packet[:-1],expected[:-1]))
        # Padded inactive rows are never projected or declared missing.
        actual.fill_(m-1);packet.copy_(expected);packet[-1,0].zero_()
        g.replay()
        self.assertEqual(last.tolist(),[0,0,0])
        self.assertEqual(packet[-1,0].item(),0)
        force.fill_(True);packet[:10,0].zero_();g.replay()
        self.assertTrue((packet[:10,0]==0).all())

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(),'requires CUDA')
    def test_cuda_fused_packer_and_compact_verifier(self):
        try:
            from .speculative_compact import PacketVerifier
        except ImportError as exc:self.skipTest(str(exc))
        from lighthead.native.lt_backend.spec_compact_path import native_row_results
        for m in (8,64):
            with self.subTest(m=m):
                dev='cuda';n=1024;stride=n//2;k=20;w=64
                gen=torch.Generator(device=dev).manual_seed(12701)
                rank_order=torch.rand((m,n),device=dev,generator=gen).argsort(dim=1)
                reference=(rank_order.float()/64-8).half()
                keys=torch.arange(stride,device=dev,dtype=torch.int32)[None,:].expand(m,-1).contiguous()
                route=torch.ones((),device=dev,dtype=torch.int32)
                packets=[pack_candidates(keys,reference[:,r*stride:(r+1)*stride].contiguous().float(),
                                          route,stride,r*stride,n,k,w) for r in (0,1)]
                packet=torch.cat(packets,1)
                self.check_support(reference,merge_candidates(packet,n,stride,2,k,w),k)
                v=PacketVerifier(m,n,stride,2,k,w,reference.device,False)
                self.assertTrue(v.qualify(packet,reference),v.qualification_issue)
                if m==64:
                    a,t=native_row_results(reference,v.spec_k,v.spec_p,v.spec_temperature,
                        v.spec_next_draft,v.spec_seeds,v.spec_positions,v.fp64)
                    for forced in (5,9,17):
                        v.force_rescue.zero_();v.force_rescue[:forced].fill_(True)
                        v.graph.replay()
                        status,direct,rescued=v.read.tolist()
                        self.assertEqual(status,1)
                        self.assertGreaterEqual(rescued,forced)
                        self.assertEqual(direct+rescued,m)
                        self.assertTrue(torch.equal(a,v.spec_accept))
                        self.assertTrue(torch.equal(t[~a],v.spec_token[~a]))
                    v.force_rescue.fill_(True);v.graph.replay()
                    self.assertEqual(v.read[0].item(),2)
                    v.force_rescue.zero_()
                # Corrupt one sender on a single row; compact cannot claim the step.
                broken=packet.clone();broken[0,w+1].zero_()
                v.stage_packet(broken);v.graph.replay()
                self.assertEqual(v.read[0].item(),0)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(),'requires CUDA')
    def test_cuda_compact_sampler_buckets(self):
        try:
            from .speculative_compact import _plan
            import triton as tr
        except ImportError as exc:self.skipTest(str(exc))
        m=128;dev='cuda';qs=(4,8,16,32)
        head=torch.ones(m,device=dev,dtype=torch.bool)
        certain=torch.ones_like(head)
        actual=torch.full((),m,device=dev,dtype=torch.int32)
        rows=torch.empty(qs[-1],device=dev,dtype=torch.int64)
        count=torch.empty((),device=dev,dtype=torch.int32)
        flags=torch.empty(len(qs),device=dev,dtype=torch.bool)
        read=torch.empty(3,device=dev,dtype=torch.int32)
        def execute():
            _plan[(1,)](head,certain,actual,rows,count,flags,read,
                       m,qs,tr.next_power_of_2(m),num_warps=1)
        execute()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):execute()
        for missing,q in ((0,0),(1,4),(5,8),(9,16),(17,32),(33,0)):
            certain.fill_(True);certain[:missing].zero_();g.replay()
            self.assertEqual(count.item(),missing)
            self.assertEqual([v for v,ok in zip(qs,flags.tolist()) if ok],[q] if q else [])
            self.assertEqual(read.tolist(),[2 if missing>32 else 1,m-missing,missing if q else 0])
            if q:self.assertEqual(rows[:missing].tolist(),list(range(missing)))
        # No padded row can trigger rescue and no invalid active head
        # packet can be made valid by the candidate-only sampler.
        actual.fill_(64);certain.fill_(True);certain[64:].zero_()
        g.replay();self.assertEqual(read.tolist(),[1,64,0])
        head[0].zero_();g.replay();self.assertEqual(read[0].item(),0)
        self.assertFalse(flags.any().item())

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(),'requires CUDA')
    def test_cuda_graph_packet_and_replay(self):
        reference,pairs=self.inputs('cuda')
        route=torch.ones((),device='cuda',dtype=torch.int32)
        side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
        def run():
            return [pack_candidates(keys,vals,route,n,start,10,2,4) for keys,vals,n,start in pairs]
        with torch.cuda.stream(side):run()
        torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):packets=run()
        for _ in range(2):
            graph.replay()
            self.check_support(reference,merge_candidates(torch.cat(packets,1),10,6,2,2,4),2)
        route.zero_();graph.replay()
        self.assertIsNone(merge_candidates(torch.cat(packets,1),10,6,2,2,4))


if __name__=='__main__':unittest.main()
