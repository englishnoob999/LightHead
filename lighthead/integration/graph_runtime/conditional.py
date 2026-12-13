"""CUDA conditional graph with exact live stock fallback, no hot-path host predicate read."""
from collections import deque


def capture_if(graph, pred, body):
    # PyTorch CUDA graph internal binding; capability is checked explicitly.
    if not all(hasattr(graph, k) for k in ('begin_capture_to_if_node','end_capture_to_conditional_node')):
        raise RuntimeError('CUDA conditional node bindings absent in this torch build; run lighthead gpu-info --require-conditional')
    graph.begin_capture_to_if_node(pred.reshape(()))
    try:
        body()
    finally:
        graph.end_capture_to_conditional_node()


class ConditionalPath:
    def __init__(self, head, x, stock_fn, count_routes=False):
        import torch
        self.head=head
        self.x=x.clone()
        self.force=torch.zeros((),device=x.device,dtype=torch.bool)
        self.counter=torch.zeros((),device=x.device,dtype=torch.int64) if count_routes else None
        self.graph=torch.cuda.CUDAGraph()
        side=torch.cuda.Stream(device=x.device)
        side.wait_stream(torch.cuda.current_stream(x.device))
        with torch.cuda.stream(side):
            for _ in range(3):
                head.path(self.x,head.a.final_cap)
                stock_fn(self.x)
        torch.cuda.current_stream(x.device).wait_stream(side)
        torch.cuda.synchronize(x.device)
        with torch.cuda.graph(self.graph):
            self.hold=head.path(self.x,head.a.final_cap)
            y,good,*_=self.hold
            self.y=y.reshape(1,-1)
            self.good=good.reshape(()) & ~self.force
            # The candidate output is already populated. Overwrite it only in IF body.
            def fallback():
                ref=stock_fn(self.x)
                if ref.shape!=self.y.shape or ref.dtype!=self.y.dtype:
                    raise RuntimeError('conditional stock output shape/dtype mismatch')
                self.y.copy_(ref)
            capture_if(self.graph,~self.good,fallback)
            if self.counter is not None:self.counter.add_(self.good)

    def run(self,x):
        self.x.copy_(x)
        self.graph.replay()
        return self.y,self.good

    def probe(self,x,force=False):
        # Startup qualification only. Never used by the speed path.
        self.force.fill_(force)
        y,good=self.run(x)
        ok=bool(good.item())
        result=y.clone()
        self.force.zero_()
        return result,ok


class AsyncFlags:
    """Route accounting: pinned D2H + event polling; never wait for a GPU flag.

    The queue cannot overwrite an in-flight slot. Overflow fails loudly instead
    of synchronizing or dropping accounting records. Intended for C1 only.
    """
    def __init__(self, counts, size=128):
        import torch
        self.counts=counts
        self.slots=[(torch.empty((),dtype=torch.bool,device='cpu',pin_memory=True),
                     torch.cuda.Event()) for _ in range(size)]
        self.free=deque(range(size));self.pending=deque()

    def poll(self):
        while self.pending:
            i=self.pending[0];host,event=self.slots[i]
            if not event.query():break
            self.pending.popleft()
            # CPU tensor, event already complete. No CUDA synchronization.
            if bool(host.item()):self.counts['conditional_graph_accepted']+=1
            else:self.counts['conditional_graph_fallback']+=1
            self.free.append(i)
        self.counts['conditional_graph_pending']=len(self.pending)

    def enqueue(self,flag):
        self.poll()
        if not self.free:raise RuntimeError('conditional fallback asynchronous route accounting queue full')
        i=self.free.popleft();host,event=self.slots[i]
        host.copy_(flag,non_blocking=True)
        event.record()
        self.pending.append(i)
        self.counts['conditional_graph_pending']=len(self.pending)


class BatchFlags:
    """One asynchronous cumulative snapshot at audit flush, not per token.
    Counts may lag at CSV boundaries; pending measures that lag explicitly.
    Counter is incremented on the graph stream, after conditional selection.
    """
    def __init__(self, counts, counter):
        import torch
        self.counts=counts;self.counter=counter
        self.host=torch.empty((),dtype=torch.int64,device='cpu',pin_memory=True)
        self.event=torch.cuda.Event();self.inflight=None;self.completed=0
    def poll(self):
        if self.inflight is not None and self.event.query():
            accepted=int(self.host.item());submitted=self.inflight
            if not 0<=accepted<=submitted:raise RuntimeError('conditional fallback invalid snapshot counter')
            self.counts['conditional_graph_accepted']=accepted
            self.counts['conditional_graph_fallback']=submitted-accepted
            self.completed=submitted;self.inflight=None
        self.counts['conditional_graph_pending']=self.counts['conditional_graph_attempted']-self.completed
    def enqueue(self,flag):
        # No host transfer, event, or poll in the per-token path.
        self.counts['conditional_graph_pending']=self.counts['conditional_graph_attempted']-self.completed
    def snapshot(self):
        self.poll();attempted=self.counts['conditional_graph_attempted']
        if self.inflight is None and attempted>self.completed:
            self.host.copy_(self.counter,non_blocking=True)
            self.event.record();self.inflight=attempted

class PrivateStock:
    """Control: put the unchanged stock head in a standalone CUDA graph."""
    def __init__(self,x,stock_fn):
        import torch
        self.x=x.clone();self.graph=torch.cuda.CUDAGraph()
        side=torch.cuda.Stream(device=x.device);side.wait_stream(torch.cuda.current_stream(x.device))
        with torch.cuda.stream(side):
            for _ in range(3):stock_fn(self.x)
        torch.cuda.current_stream(x.device).wait_stream(side)
        torch.cuda.synchronize(x.device)
        with torch.cuda.graph(self.graph):self.y=stock_fn(self.x)
    def run(self,x):
        self.x.copy_(x);self.graph.replay();return self.y
