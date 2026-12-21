"""GPU-only conditional sampler. Full-sized buffers are cold fallback/audit buffers."""


def qualify_temperature(t,width,device,dtype=None):
    """Exhaust the finite binary16 domain on the installed temperature kernel.
    Not a formal verification of the compiler; strict-order check is a release gate.
    """
    import torch
    from vllm.v1.worker.gpu.sample.gumbel import apply_temperature
    h=torch.arange(65536,device=device,dtype=torch.int32).to(torch.int16).view(dtype or torch.float16)
    h=h[torch.isfinite(h)].sort().values.float()
    if dtype==torch.bfloat16:
        h=h[(h==0)|((h.abs()>=2.**-104)&(h.abs()<=2.**40))]
    temp=torch.tensor([t],device=device,dtype=torch.float32)
    dense=h.view(1,-1).clone();apply_temperature(dense,torch.zeros(1,device=device,dtype=torch.int32),temp)
    pad=(-h.numel())%width
    comp=torch.nn.functional.pad(h,(0,pad)).reshape(-1,width).clone()
    apply_temperature(comp,torch.zeros(comp.shape[0],device=device,dtype=torch.int32),temp)
    d=dense.flatten()
    if not torch.equal(d.view(torch.int32),comp.flatten()[:h.numel()].view(torch.int32)) or not bool(torch.isfinite(d).all().item()):
        raise RuntimeError('compact sampler compact/native temperature bit qualification failed')
    if not bool(((h[1:]==h[:-1])|(d[1:]>d[:-1])).all().item()):
        raise RuntimeError('compact sampler temperature does not preserve strict ordering of binary16 values')
    return int(h.numel())

class Routes:
    def __init__(self,counts,counter):
        import torch
        self.c=counts;self.counter=counter;self.host=torch.empty(5,dtype=torch.int64,pin_memory=True)
        self.event=torch.cuda.Event();self.inflight=None;self.completed=0
    def snapshot(self):
        if self.inflight is not None and self.event.query():
            nums=self.host.tolist();n=self.inflight
            if sum(nums)!=n:raise RuntimeError('compact sampler route accounting mismatch')
            self.c['compact_filter_fast']=nums[0];self.c['compact_filter_fallback']=sum(nums[1:])
            for i,name in enumerate(('fast','sampler_only','tie_stock','head_stock','malformed_stock')):
                self.c['compact_filter_route_'+name]=nums[i]
            self.completed=n;self.inflight=None
        n=self.c['compact_filter_attempted']
        if self.inflight is None and n>self.completed:
            self.host.copy_(self.counter,non_blocking=True);self.event.record();self.inflight=n
        self.c['compact_filter_pending']=n-self.completed
