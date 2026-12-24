"""Opt-in CUDA Graph fork/join for independent hidden-state norms.

All output buffers are allocated by the root stream before forking. The
auxiliary stream writes them, then joins before any seed/residual consumer
or allocator reuse. No host synchronization and no arithmetic changes.
"""
import os


def enabled(env=None):
    env=os.environ if env is None else env
    return env.get('LIGHTHEAD_COARSE_NORM_OVERLAP')=='1'


def shapes(ms,env=None):
    env=os.environ if env is None else env
    if not enabled(env):return set()
    minimum=int(env.get('LIGHTHEAD_COARSE_NORM_MIN_M','16'))
    if minimum<1:raise ValueError('coarse norm minimum M must be positive')
    return {m for m in ms if m>=minimum}


class NormOverlap:
    def __init__(self,device,ms):
        import torch
        self.device=device;self.ms=set(ms)
        # Create the side stream before any CUDA graph capture.
        self.stream=torch.cuda.Stream(device=device)

    def run(self,coarse,norms):
        import torch
        root=torch.cuda.current_stream(self.device)
        self.stream.wait_stream(root)
        try:
            with torch.cuda.stream(self.stream):
                norms()
            return coarse()
        finally:
            # PyTorch captures these stream waits as graph dependencies.
            # This is a GPU-side join; root never reads a partial norm.
            root.wait_stream(self.stream)


def qualify(head,x):
    """Fresh graph replay must preserve all three norm outputs bitwise."""
    import torch
    from .native import capture
    m=x.shape[0];overlap=head.norm_overlap
    probe=x.clone()
    g,parallel=capture(lambda:head.coarse_and_norm(probe,None),x.device)
    rng=torch.Generator(device=x.device).manual_seed(71391+m)
    try:
        for scale in (.125,1.):
            probe.copy_(torch.randn(probe.shape,device=x.device,dtype=x.dtype,generator=rng)*scale)
            overlap.ms.discard(m)
            try:serial=head.coarse_and_norm(probe,None)
            finally:overlap.ms.add(m)
            g.replay()
            # hp/coarse may use a tuned Humming reduction. Its existing
            # outward interval checks remain independent. The scheduling
            # change must preserve hn, grouped norms and bad flags exactly.
            if not all(torch.equal(a,b) for a,b in zip(serial[2:],parallel[2:])):
                return False
        return True
    finally:
        torch.cuda.synchronize(x.device)
