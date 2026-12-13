"""Head graph retains compact IDs and FP16 values. Dense stock buffer is written
only on the existing head failure branch. Startup probes still materialize dense.
"""
from lighthead.integration.graph_runtime.conditional import capture_if

class CompactPath:
    latest=None
    def __init__(self,head,x,stock_fn,count_routes=False):
        import torch
        self.head=head;self.x=x.clone();self.stock_fn=stock_fn
        self.force=torch.zeros((),device=x.device,dtype=torch.bool)
        self.counter=torch.zeros((),device=x.device,dtype=torch.int64) if count_routes else None
        self.full=torch.empty((1,head.n),device=x.device,dtype=torch.float16)
        side=torch.cuda.Stream(device=x.device);side.wait_stream(torch.cuda.current_stream(x.device))
        with torch.cuda.stream(side):
            for _ in range(3):head.path(self.x,head.a.final_cap);stock_fn(self.x)
        torch.cuda.current_stream(x.device).wait_stream(side);torch.cuda.synchronize(x.device)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.hold=head.path(self.x,head.a.final_cap)
            self.y=self.hold[0];self.keys=self.hold[-1]
            self.good=self.hold[1].reshape(())&~self.force
            def fallback():self.full.copy_(stock_fn(self.x))
            capture_if(self.graph,~self.good,fallback)
            if self.counter is not None:self.counter.add_(self.good)
        CompactPath.latest=self
    def run(self,x):
        self.x.copy_(x);self.graph.replay();return self.y,self.good
    def probe(self,x,force=False):
        import torch
        self.force.fill_(force);y,good=self.run(x);ok=bool(good.item())
        if ok:
            out=torch.full((1,self.head.n+1),-torch.inf,device=y.device,dtype=y.dtype)
            out.scatter_(1,self.keys.view(1,-1),y);out=out[:,:self.head.n]
        else:out=self.full.clone()
        self.force.zero_();return out,ok
