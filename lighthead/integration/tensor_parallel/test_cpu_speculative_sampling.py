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
        self.check_support(reference,projection.project(x),2)
        self.assertIsNone(projection.project(None,rows=3))
        self.assertTrue((gather.call_args.args[0]==-1).all())
        self.assertEqual(projection.counts['spec_sampling_accelerated_rows'],3)
        self.assertEqual(projection.counts['spec_sampling_fallback_rows'],3)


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
        self.assertIsNone(proj.project(x,runner=NS(),batch=NS()))
        self.assertEqual(count['spec_sampling_compact_rows'],2)
        self.assertEqual(count['spec_sampling_sampler_rescue_rows'],1)
        self.assertEqual(count['spec_sampling_native_rows'],3)
        self.assertEqual(count['spec_sampling_fallback_rows'],3)
        self.assertEqual(count['spec_sampling_attempted_rows'],9)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(),'requires CUDA')
    def test_cuda_fused_packer_and_compact_verifier(self):
        try:
            from .speculative_compact import PacketVerifier
        except ImportError as exc:self.skipTest(str(exc))
        dev='cuda';m=8;n=1024;stride=n//2;k=20;w=64
        gen=torch.Generator(device=dev).manual_seed(12701)
        # Unique FP16 scores, shuffled per row across both ranks. Avoid
        # depending on an unrecognized backend's cutoff tie policy.
        rank_order=torch.rand((m,n),device=dev,generator=gen).argsort(dim=1)
        reference=(rank_order.float()/64-8).half()
        keys=torch.arange(stride,device=dev,dtype=torch.int32)[None,:].expand(m,-1).contiguous()
        route=torch.ones((),device=dev,dtype=torch.int32)
        packets=[pack_candidates(keys,reference[:,r*stride:(r+1)*stride].contiguous().float(),
                                  route,stride,r*stride,n,k,w) for r in (0,1)]
        packet=torch.cat(packets,1)
        self.check_support(reference,merge_candidates(packet,n,stride,2,k,w),k)
        v=PacketVerifier(m,n,stride,2,k,w,reference.device,False)
        self.assertTrue(v.qualify(packet,reference))
        # Corrupt one sender on a single row; compact cannot claim the step.
        broken=packet.clone();broken[0,w+1].zero_()
        v.stage_packet(broken);v.graph.replay()
        self.assertEqual(v.read[0].item(),0)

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
