"""Exercise explicit workspace full descriptor on conditional and peer replay."""
import tempfile
import unittest
from pathlib import Path
try:
    import torch
    CUDA=torch.cuda.is_available()
except ImportError:
    CUDA=False


@unittest.skipUnless(CUDA,'requires CUDA and CUDA Toolkit')
class ExplicitFullGPU(unittest.TestCase):
    def test_explicit_workspace_peer_conditional(self):
        from .native import Native,open_library,qualify_explicit_full
        gen=torch.Generator(device='cuda').manual_seed(194)
        m,n,d=4,1024,256
        # Dyadic bounded inputs: stable FP32 accumulation and BF16 rounding.
        weights=tuple(torch.randint(-4,5,(n,d),device='cuda',generator=gen).to(torch.bfloat16)/16 for _ in range(2))
        probes=tuple(torch.randint(-4,5,(m,d),device='cuda',generator=gen).to(torch.bfloat16)/16 for _ in range(2))
        torch.nn.functional.linear(probes[0],weights[0])
        with tempfile.TemporaryDirectory() as tmp:
            lib=open_library(Path(tmp))
            b=Native(lib,weights[0],m,4*1024**2,32)
            try:
                match=False
                for i in range(len(b.full)):
                    b.index=i
                    try:
                        match=all(qualify_explicit_full(b,w,probes) for w in weights)
                    except RuntimeError:match=False
                    if match:break
                self.assertTrue(match,'no explicit descriptor matched both shards')
                for w in weights:
                    for x in probes:
                        self.assertTrue(torch.equal(b.full_linear(x,w).view(torch.int16),torch.nn.functional.linear(x,w).view(torch.int16)))
            finally:b.close()


if __name__=='__main__':unittest.main()
