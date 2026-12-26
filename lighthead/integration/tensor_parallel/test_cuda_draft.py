"""CUDA graph tests for mapped TP2 draft packets; no model download."""
import unittest
try:
    import torch
except ImportError:
    torch=None


@unittest.skipUnless(torch is not None and torch.cuda.is_available(),'CUDA required')
class DraftPacketsGPU(unittest.TestCase):
    def test_tp1_physical_padding_never_wins(self):
        from .speculative_draft import DraftNative
        from lighthead.integration.vllm.mapped_draft import LocalMappedDraft
        # Match the real checkpoint: 50000 mapped tokens, 48 physical pad
        # rows. Padding deliberately has higher scores than every real row.
        dev='cuda';n=50000;physical=50048;m=3
        targets=torch.arange(1,n+1,device=dev,dtype=torch.int32).flip(0).contiguous()
        x=torch.zeros((m,2),device=dev,dtype=torch.float16)
        raw=torch.full((m,physical),-2.,device=dev,dtype=torch.float16)
        raw[:,n:]=100.
        raw[0,0]=3.;raw[0,n-1]=3.
        raw[1,:n]=torch.nan
        raw[2,4]=torch.inf;raw[2,8]=torch.inf
        packet=torch.full((m,),-1,device=dev,dtype=torch.int64)
        def stock(z):return raw[:len(z)]
        native={m:DraftNative(x,packet,targets,stock,conditional=False,token_only=True)}
        projection=LocalMappedDraft(x,packet,native)
        def ref():
            logits=raw.new_full((m,n+1),-torch.inf)
            logits[:,targets.long()]=raw[:,:n]
            return logits.masked_fill(logits.isnan(),-torch.inf).argmax(dim=1)
        for _ in range(2):
            self.assertTrue(torch.equal(projection.project(x,force=True),ref()))
            raw[:,n:]*=-1
            raw[0,n-1]-=2
        native[m].graph.reset()

    def test_native_token_only_bf16_extreme_values(self):
        from .draft_kernels import dense_tokens
        logits=torch.tensor([[1e20,1e20,-1e20],[float('nan'),-float('inf'),float('nan')],
                             [-1e20,-1e20,-1e21]],device='cuda',dtype=torch.bfloat16)
        targets=torch.tensor([7,2,3],device='cuda',dtype=torch.int32)
        tokens=torch.full((3,),99,device='cuda',dtype=torch.int64)
        dense_tokens(logits,targets,tokens)
        self.assertEqual(tokens.tolist(),[2,0,2])

    def test_native_ties_nans_and_conditional_graph(self):
        from .draft_kernels import dense_winners,merge_packets
        from lighthead.integration.graph_runtime.conditional import capture_if
        dev='cuda';n=1033;m=4
        # Mapping deliberately swaps vocabulary order across and within shards.
        ids0=torch.arange(0,2*n,2,device=dev,dtype=torch.int32).flip(0).contiguous()
        ids1=torch.arange(1,2*n,2,device=dev,dtype=torch.int32).flip(0).contiguous()
        a=torch.full((m,n),-2.,device=dev,dtype=torch.float16)
        b=a.clone();a[0,0]=3.;b[0,0]=3.;b[0,-1]=3.
        a[1].fill_(torch.nan);b[1].fill_(-torch.inf)
        a[2,-1]=torch.inf;b[2,-1]=torch.inf
        a[3,1]=1.;b[3,1]=2.
        pa=torch.full((m,),-1,device=dev,dtype=torch.int64);pb=pa.clone()
        def run(if_body):
            if_body((pa<0).any(),lambda:dense_winners(a,ids0,pa))
            if_body((pb<0).any(),lambda:dense_winners(b,ids1,pb))
            return merge_packets(torch.stack((pa,pb),dim=1))
        def ref():
            z=a.new_full((m,2*n),-torch.inf)
            z[:,ids0.long()]=a;z[:,ids1.long()]=b
            return z.masked_fill(z.isnan(),-torch.inf).argmax(1)
        side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):run(lambda p,b:b())
        torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
        self.assertTrue(torch.equal(merge_packets(torch.stack((pa,pb),1)),ref()))
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):out=run(lambda p,b:capture_if(g,p,b))
        for _ in range(3):
            pa.fill_(-1);pb.fill_(-1);g.replay()
            self.assertTrue(torch.equal(out,ref()))
            # Preserve already populated packets in the dense rescue.
            before=pa.clone();pb.fill_(-1);g.replay()
            self.assertTrue(torch.equal(pa,before));self.assertTrue(torch.equal(out,ref()))
            b[3,1].neg_()
        g.reset()

    def test_interval_packets_direct_tie_and_padding(self):
        import triton as tr
        from .draft_kernels import interval_packet,exact_packet
        dev='cuda';m=4;n=8;s=2;c=4
        targets=torch.tensor([8,1,7,4,5,0,2,3],device=dev,dtype=torch.int32)
        seed=torch.tensor([[0,1]]*m,device=dev,dtype=torch.int64)
        sl=torch.tensor([[3.,1.],[3.,1.],[3.,1.],[3.,1.]],device=dev)
        su=sl.clone()
        terminal=torch.zeros((m,n),device=dev,dtype=torch.int32);terminal[:,0]=2
        count=torch.ones(m,device=dev,dtype=torch.int32);counts=count+s
        lower=torch.full((m,n),-2.,device=dev);upper=lower.clone()
        lower[:,2]=2.;upper[:,2]=2.;upper[1,2]=3.;lower[2,2]=3.;upper[2,2]=3.
        mask=torch.zeros((m,n),device=dev,dtype=torch.bool);mask[:,:3]=True
        bad=torch.zeros(m,device=dev,dtype=torch.int32)
        force=torch.zeros((),device=dev,dtype=torch.bool);actual=torch.tensor(3,device=dev,dtype=torch.int32)
        packet=torch.empty(m,device=dev,dtype=torch.int64);done=torch.empty(m,device=dev,dtype=torch.bool)
        def run():
            interval_packet[(m,)](seed,sl,su,terminal,count,counts,lower,upper,mask,bad,targets,
              force,actual,packet,done,n,9,s,c,tr.next_power_of_2(c),num_warps=4)
        run()
        self.assertEqual((packet[:3]>>16).tolist(),[8,-1,7])
        self.assertEqual(done.tolist(),[True,False,True,True])
        keys=torch.tensor([[8,1,7,99]]*m,device=dev,dtype=torch.int32)
        lo=torch.tensor([[3.,1.,2.,0.]]*m,device=dev);hi=lo.clone()
        exact_packet[(m,)](keys,lo,hi,count,counts,bad,actual,force,packet,done,9,s,c,c,num_warps=4)
        self.assertEqual((packet[:3]>>16).tolist(),[8,8,7])
        force.fill_(True);run()
        self.assertEqual(packet.tolist(),[-1]*m)


if __name__=='__main__':unittest.main()
