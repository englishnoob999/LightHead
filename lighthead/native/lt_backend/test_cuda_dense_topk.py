"""Exact dense rescue Top-k, including conditional graph replay."""
import unittest
try:
    import torch
    CUDA=torch.cuda.is_available()
except ImportError:
    CUDA=False


@unittest.skipUnless(CUDA,'CUDA required')
class DenseTopKGPU(unittest.TestCase):
    def test_full_vocabulary_values_and_id_ties(self):
        from .dense_topk import dense_topk,qualify_dense_topk
        for dtype in (torch.float16,torch.bfloat16):
            with self.subTest(dtype=dtype):
                self.assertTrue(qualify_dense_topk(124160,64,dtype,'cuda'))
                base=torch.arange(3111,device='cuda',dtype=torch.int64)
                z=torch.stack(((base%17-8).to(dtype),torch.zeros_like(base,dtype=dtype)))
                # signed zeros compare equal, select ascending original IDs
                z[1,::2]=-0.
                for k in (1,20,64,65,129,256):
                    vals,ids=dense_topk(z,k)
                    expected=z.argsort(dim=1,stable=True,descending=True)[:,:k]
                    # Do not rely on any native signed-zero tie order.
                    expected[1]=torch.arange(k,device=z.device)
                    self.assertTrue(torch.equal(ids,expected))
                    self.assertTrue(torch.equal(vals.view(torch.int16),z.gather(1,expected).view(torch.int16)))

    def test_spec_extra_candidate_cutoff_tie_witness(self):
        from .dense_topk import dense_topk
        from lighthead.integration.tensor_parallel.speculative_local import _finish_dense_packet
        n,w,k=129,64,20
        for dtype in (torch.float16,torch.bfloat16):
            z=torch.stack((torch.arange(n,device='cuda',dtype=dtype),torch.ones(n,device='cuda',dtype=dtype)))
            vals,idx=dense_topk(z,w+1)
            packet=torch.zeros((2,w+1),device=z.device,dtype=torch.int64)
            rows=torch.arange(2,device=z.device,dtype=torch.int64)
            count=torch.tensor(2,device=z.device,dtype=torch.int32)
            flag=torch.tensor(True,device=z.device)
            valid=torch.isfinite(z).all(1)
            _finish_dense_packet[(2,)](idx,vals,valid,rows,count,flag,packet,
                n,0,n,k,w,w+1,128,BF16=dtype==torch.bfloat16,num_warps=4)
            self.assertEqual(packet[:,0].tolist(),[1,0])
            self.assertTrue(torch.equal(packet[0,1:k+1]>>16,torch.arange(n-k,n,device=z.device)))

    def test_conditional_graph_replay_and_invalid_rows(self):
        from .dense_topk import dense_topk
        from lighthead.integration.graph_runtime.lifecycle import warmup_stream,capture_branches
        for dtype in (torch.float16,torch.bfloat16):
            with self.subTest(dtype=dtype):
                m,n,k=4,4099,48
                z=torch.zeros((m,n),device='cuda',dtype=dtype)
                flag=torch.ones((),device='cuda',dtype=torch.bool)
                out=torch.full((m,k),-float('inf'),device='cuda',dtype=dtype)
                ids=torch.full((m,k),n,device='cuda',dtype=torch.int64)
                def child():
                    v,i=dense_topk(z,k)
                    out.copy_(v);ids.copy_(i)
                with warmup_stream(z.device):child()
                g=torch.cuda.CUDAGraph()
                with capture_branches(g) as if_body:if_body(flag,child)
                # The if_body closure retains the CUDAGraph. Rebinding that
                # closure inside the next capture can destroy/reset the old
                # graph while CUDA is capturing, invalidating the new graph.
                del if_body
                for phase in range(3):
                    z.copy_(torch.arange(m*n,device=z.device).reshape(m,n).remainder(101).to(dtype))
                    if phase==1:
                        z[0].fill_(float('nan'));z[0,1025]=-3.
                        z[1,7]=float('inf');z[1,9]=-float('inf')
                        z[2].fill_(0);z[2,::2]=-0.
                    if phase==2:
                        flag.zero_();out.fill_(17);ids.fill_(-1)
                    g.replay()
                    if phase==2:
                        self.assertTrue(bool((out==17).all() and (ids==-1).all()))
                        continue
                    finite=torch.isfinite(z)
                    ref_z=torch.where(finite,z,-float('inf'))
                    # Canonical zero for tie ranking only; gather original values.
                    ref_z=torch.where(ref_z==0,0,ref_z)
                    expected=ref_z.argsort(dim=1,descending=True,stable=True)[:,:k]
                    good=finite.gather(1,expected)
                    if phase==1:expected[2]=torch.arange(k,device=z.device)
                    ref_vals=torch.where(good,z.gather(1,expected),-float('inf'))
                    expected=torch.where(good,expected,n)
                    self.assertTrue(torch.equal(ids,expected))
                    self.assertTrue(torch.equal(out.view(torch.int16),ref_vals.view(torch.int16)))
                torch.cuda.synchronize(z.device)
                del g


if __name__=='__main__':unittest.main()
