"""Exact dynamic rank selection from rounded lower bounds, CUDA IF replay."""
import unittest
try:
    import torch
    CUDA=torch.cuda.is_available()
except ImportError:
    CUDA=False


@unittest.skipUnless(CUDA,'CUDA required')
class RadixCutoffGPU(unittest.TestCase):
    def test_actual_vocab_and_dynamic_k(self):
        from .radix_cutoff import qualify_radix_cutoff,radix_lower_cutoff
        from lighthead.sampling.policy import lower_cutoff
        for dtype in (torch.float16,torch.bfloat16,torch.float32):
            self.assertTrue(qualify_radix_cutoff(248320,dtype,'cuda'))
            x=torch.arange(4099,device='cuda').remainder(37).float().sub_(18).to(dtype)
            rows=x.repeat(4,1)
            rows[0].fill_(0);rows[0,::2]=-0.
            rows[1,0]=float('inf');rows[2].fill_(-float('inf'))
            k=torch.tensor([20,1,4096,1024],device='cuda',dtype=torch.int32)
            self.assertTrue(torch.equal(radix_lower_cutoff(rows,k,4096),lower_cutoff(rows,k,4096)))
            rows[3,0]=float('nan')
            self.assertTrue(bool(torch.isnan(radix_lower_cutoff(rows,k,4096)[3])))

    def test_conditional_graph_replay(self):
        from .radix_cutoff import radix_lower_cutoff
        from lighthead.sampling.policy import lower_cutoff
        from lighthead.integration.graph_runtime.lifecycle import warmup_stream,capture_branches
        for dtype in (torch.float16,torch.bfloat16,torch.float32):
            with self.subTest(dtype=dtype):
                m,n,cap=5,3111,1024
                z=torch.zeros((m,n),device='cuda',dtype=dtype)
                k=torch.full((m,),20,device='cuda',dtype=torch.int32)
                out=torch.zeros(m,device='cuda',dtype=torch.float32)
                flag=torch.ones((),device='cuda',dtype=torch.bool)
                def child():out.copy_(radix_lower_cutoff(z,k,cap))
                with warmup_stream(z.device):child()
                g=torch.cuda.CUDAGraph()
                with capture_branches(g) as if_body:if_body(flag,child)
                del if_body
                for phase in (0,1,2):
                    z.copy_(torch.arange(m*n,device=z.device).reshape(m,n).remainder(phase*19+17).to(dtype)-7)
                    k.copy_(torch.tensor([1,20,65,512,1024],device=z.device))
                    if phase==2:
                        flag.zero_();out.fill_(-97.)
                    g.replay()
                    if phase==2:self.assertTrue(bool((out==-97).all()))
                    else:self.assertTrue(torch.equal(out,lower_cutoff(z,k,cap)))
                torch.cuda.synchronize()
                del g


if __name__=='__main__':unittest.main()
