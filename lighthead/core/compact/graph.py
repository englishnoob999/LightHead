"""GPU-only conditional sampler. Full-sized buffers are cold fallback/audit buffers."""
from lighthead.integration.graph_runtime.conditional import capture_if
from lighthead.native.precision.guard import fp32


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

class SamplerGraph:
    def __init__(self,path,k,p,temperature,fp64=False):
        import torch,triton as tr
        from vllm.v1.worker.gpu.sample.gumbel import apply_temperature,gumbel_sample
        from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
        from .kernels import certify,sample_compact
        self.path=path;self.k=k;self.p=p;self.t=temperature;self.fp64=fp64
        self.n=path.full.shape[1];self.m=path.y.numel();self.b=tr.next_power_of_2(self.m)
        if not 0<k<=self.m<=4096:raise ValueError('compact sampler invalid candidate capacity')
        dev=path.y.device;self.dev=dev
        self.temp_cases=qualify_temperature(temperature,self.m,dev)
        self.scaled=torch.empty_like(path.y,dtype=torch.float32)
        self.dense=torch.empty((1,self.n+1),device=dev,dtype=torch.float32)
        self.filtered=self.dense[:,:self.n]
        self.mapping=torch.zeros(1,device=dev,dtype=torch.int32)
        self.seed=torch.zeros(1,device=dev,dtype=torch.int64)
        self.pos=torch.zeros(1,device=dev,dtype=torch.int64)
        self.temperature=torch.tensor([temperature],device=dev,dtype=torch.float32)
        self.K=torch.tensor([k],device=dev,dtype=torch.int32)
        self.P=None if p==1.0 else torch.tensor([p],device=dev,dtype=torch.float32)
        self.threshold=torch.zeros((),device=dev,dtype=torch.float32)
        self.good=torch.zeros((),device=dev,dtype=torch.bool)
        self.force=torch.zeros_like(self.good)
        self.reason=torch.zeros((),device=dev,dtype=torch.int32)
        self.token=torch.empty(1,device=dev,dtype=torch.int64)
        self.counter=torch.zeros(5,device=dev,dtype=torch.int64)
        self.reason_ids=torch.arange(5,device=dev,dtype=torch.int32)
        def compact():
            self.scaled.copy_(path.y)
            if temperature!=1.:apply_temperature(self.scaled,self.mapping,self.temperature)
            certify[(1,)](self.scaled,path.keys,path.good,self.force,self.threshold,self.good,self.reason,self.m,self.n,k,p,fp32(1.-p),self.b,num_warps=4,enable_fp_fusion=False)
            sample_compact[(1,)](self.scaled,path.keys,self.threshold,self.good,self.mapping,self.seed,self.pos,self.token,self.m,self.n,self.b,fp64,num_warps=4)
        def native_filter_and_draw():
            result=apply_top_k_top_p_pytorch(self.filtered,self.K,self.P,allow_cpu_sync=False)
            self.filtered.copy_(result)
            self.token.copy_(gumbel_sample(self.filtered,self.mapping,self.temperature,self.seed,self.pos,apply_temperature=False,is_drafting=False,use_fp64=fp64))
        def candidate_fallback():
            self.dense.fill_(-torch.inf)
            self.dense.scatter_(1,path.keys.view(1,-1),self.scaled)
            native_filter_and_draw()
            # Native sort is not stable. If the top-p mask splits any equal
            # value group, the original full row may order that group differently.
            # Only that case requires the complete original logits.
            vs,perm=self.scaled.flatten().sort()
            ids=path.keys[perm]
            kept=torch.isfinite(self.dense.flatten()[ids]) & (ids<self.n)
            split=((vs[1:]==vs[:-1])&torch.isfinite(vs[1:])&(kept[1:]!=kept[:-1])).any()
            self.reason.copy_(torch.where(split,2,1))
        def full_from_head():
            self.filtered.copy_(path.full)
            if temperature!=1.:apply_temperature(self.filtered,self.mapping,self.temperature)
            native_filter_and_draw()
        def full_recompute():
            self.filtered.copy_(path.stock_fn(path.x))
            if temperature!=1.:apply_temperature(self.filtered,self.mapping,self.temperature)
            native_filter_and_draw()
        self.compact=compact;self.candidate_fallback=candidate_fallback
        side=torch.cuda.Stream(device=dev);side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            # Initialize all cold paths before capture, never read uninitialized full row.
            path.full.copy_(path.stock_fn(path.x))
            compact();candidate_fallback();full_from_head();full_recompute()
        torch.cuda.current_stream(dev).wait_stream(side);torch.cuda.synchronize(dev)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            compact()
            capture_if(self.graph,self.reason==1,candidate_fallback)
            capture_if(self.graph,self.reason==3,full_from_head)
            capture_if(self.graph,(self.reason==2)|(self.reason==4),full_recompute)
            self.counter.add_(self.reason_ids==self.reason)
        # Verify both natural and forced fallback on this graph, using the true stock row.
        self.force.fill_(True);self.graph.replay();self.check_stock();self.force.zero_()
        self.graph.replay();self.check_stock();self.counter.zero_()
        torch.cuda.synchronize(dev)
    def run(self,seed,pos):
        self.seed.copy_(seed.reshape(1));self.pos.copy_(pos.reshape(1));self.graph.replay()
        return self.token.clone()
    def materialize(self):
        import torch
        if int(self.reason.item())!=0:return self.filtered.clone()
        out=torch.full((1,self.n+1),-torch.inf,device=self.dev,dtype=torch.float32)
        out.scatter_(1,self.path.keys.view(1,-1),torch.where(self.scaled>=self.threshold,self.scaled,-torch.inf))
        return out[:,:self.n]
    def check_stock(self):
        import torch
        from vllm.v1.worker.gpu.sample.gumbel import apply_temperature,gumbel_sample
        from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
        x=self.path.stock_fn(self.path.x).float()
        if self.t!=1.:apply_temperature(x,self.mapping,self.temperature)
        ref=apply_top_k_top_p_pytorch(x,self.K,self.P,allow_cpu_sync=False)
        token=gumbel_sample(ref,self.mapping,self.temperature,self.seed,self.pos,apply_temperature=False,is_drafting=False,use_fp64=self.fp64)
        if not torch.equal(self.materialize().view(torch.int32),ref.view(torch.int32)) or not torch.equal(self.token,token):
            raise RuntimeError('compact sampler graph qualification disagrees with full-stock Native sampler')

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
