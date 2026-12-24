"""Bitwise comparison of the real shared prologue and captured fork/join."""
import unittest
try:
    import torch,triton
    CUDA=torch.cuda.is_available()
except ImportError:CUDA=False

@unittest.skipUnless(CUDA,'CUDA/Triton required')
class NormOverlapGPU(unittest.TestCase):
    def test_coarse_norm_capture_replay(self):
        from lighthead.native.lt_backend.head import NativeRescoreHead
        from lighthead.native.lt_backend.native import capture
        m,d,n=16,256,1024;dev='cuda'
        rng=torch.Generator(device=dev).manual_seed(711)
        h=object.__new__(NativeRescoreHead)
        h.w=torch.randn((n,d),device=dev,dtype=torch.float16,generator=rng)*.125
        h.n=n;h.d=d;h.ng=4;h.group_width=64
        h.perm=torch.arange(d,device=dev,dtype=torch.long).flip(0).contiguous()
        h.inv_diag=torch.ones(d,device=dev,dtype=torch.float32)
        h.group_ids=torch.arange(d,device=dev,dtype=torch.int32).reshape(4,64)
        # Small dense projection fixture; actual outward-rounded norm kernels
        # are identical to production Humming's shared prologue.
        h.project_coarse=lambda x:torch.nn.functional.linear(x,h.w)
        x=torch.randn((m,d),device=dev,dtype=torch.float16,generator=rng)
        for rowwise in (False,True):
            for approximate in (False,True):
                with self.subTest(rowwise=rowwise,approximate=approximate):
                    approx=torch.zeros((m,n),device=dev,dtype=x.dtype) if approximate else None
                    h.configure_norm_overlap([])
                    serial=h.coarse_and_norm(x,approx,rowwise=rowwise)
                    h.configure_norm_overlap([m])
                    parallel=h.coarse_and_norm(x,approx,rowwise=rowwise)
                    for a,b in zip(serial,parallel):self.assertTrue(torch.equal(a,b))
                    # Warm and capture the production fork/join, then repeatedly
                    # update input on root and compare all outputs to serial.
                    g,got=capture(lambda:h.coarse_and_norm(x,approx,rowwise=rowwise),x.device)
                    overlap=h.norm_overlap
                    for scale in (.125,1.,2.):
                        x.copy_(torch.randn(x.shape,device=x.device,dtype=x.dtype,generator=rng)*scale)
                        if approx is not None:approx.copy_(torch.randn(approx.shape,device=x.device,dtype=x.dtype,generator=rng))
                        h.norm_overlap=None
                        reference=h.coarse_and_norm(x,approx,rowwise=rowwise)
                        h.norm_overlap=overlap
                        g.replay()
                        for a,b in zip(reference,got):self.assertTrue(torch.equal(a,b))
                    torch.cuda.synchronize()
                    del g,got

if __name__=='__main__':unittest.main()
