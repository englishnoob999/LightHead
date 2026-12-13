"""Combined Head+Sampler graph; no hot-path host predicate or dense logits.
Legacy layout is the actual sparse screening sparse path, composed into the same graph.
"""
import torch
import torch.nn.functional as F
import triton as tr
from lighthead.core.batch.path import BatchPath
from lighthead.bounds.screening.path import OptimizedPath
from lighthead.bounds.screening.kernels import route_plan,fallback_flag
from lighthead.bounds.directed.kernels import native_rows
from lighthead.integration.graph_runtime.conditional import capture_if
from . import kernels as k
from .sampler import BatchSampler

class CombinedPath(BatchPath):
    def __init__(self,head,x,caps,seed_count,policy,layout,p,temp,fp64=False,graph=True):
        self.policy=policy;self.layout=layout;self.capmax=max(caps);m=x.shape[0];n=head.n;dev=x.device
        self.keys=torch.full((m,self.capmax),n,device=dev,dtype=torch.int32);self.values=torch.full((m,self.capmax),-torch.inf,device=dev,dtype=x.dtype)
        self.route_counts=torch.zeros(5,device=dev,dtype=torch.int64);self.route_ids=torch.arange(5,device=dev,dtype=torch.int32)
        self.sampler=BatchSampler(m,n,self.capmax,dev,head.sample_k,p,temp,fp64)
        # sparse screening baseline object shares the same input, shape and weights, but no separate graph.
        self.legacy=OptimizedPath(head,x,caps,seed_count,policy,False,output_mode='sparse') if layout=='legacy' else None
        super().__init__(head,x,'union',caps,{c:m for c in caps},seed_count,graph)
        self.route_counts.zero_()
    def head_execute(self,if_body,warm=False):
        x=self.x;h=self.head;dev=x.device;capmax=self.capmax
        if self.legacy is not None:
            q=self.legacy;q.x.copy_(x);q.force.copy_(self.force);q.execute(if_body,warm)
            self.state=q.state;self.bad=q.bad;self.packed_ids=q.packed_ids;self.packed_count=q.packed_count
            self.route.copy_(q.route);self.used_capacity.copy_(q.used_capacity)
            def pack():k.legacy_keys[(tr.cdiv(capmax,128),self.m)](q.packed_ids,q.packed_count,q.sparse_vals,q.state['mask'],self.keys,self.values,self.n,capmax,128,num_warps=4)
            if_body(q.route==1,pack)
            if_body(q.route==0,lambda:self.y.copy_(q.y))
            return
        s=h.compact_candidates(x,self.seed_count);self.state=s;bad=s['bad'];self.bad=bad
        self.route.zero_();self.used_capacity.zero_();ui=torch.empty(capmax,device=dev,dtype=torch.int32);bits=torch.empty_like(ui);uc=torch.zeros(1,device=dev,dtype=torch.int32)
        k.compact_union[(tr.cdiv(self.n,256),)](s['membership'],ui,bits,uc,bad,self.n,capmax,256,num_warps=4)
        self.packed_ids=ui;self.packed_count=uc
        flags=torch.empty(len(self.native),device=dev,dtype=torch.bool)
        route_plan[(1,)](uc,s['ok'],self.force,bad,flags,self.n,tuple(self.native),num_warps=1)
        # Interval policy remains available, materializing the membership mask only
        # for the strong bit-certificate route, not for the qualified fast route.
        if self.policy=='interval':
            mask=torch.empty((self.m,self.n),device=dev,dtype=torch.bool)
            k.materialize_mask[(tr.cdiv(self.n,256),self.m)](s['membership'],mask,self.n,256,num_warps=4)
        for i,cap in enumerate(self.native):
            def body(cap=cap):
                vals=F.linear(x,self.gather(ui,uc,cap,bad))
                if self.policy=='interval':
                    native_rows[(cap,self.m)](x,h.w,h.wn,s['hn'],ui,uc,mask,vals,bad,bad,bad,self.n,self.d,cap,h.acc,tr.next_power_of_2(self.d),False,True,num_warps=4,enable_fp_fusion=False)
                k.pack_sparse[(tr.cdiv(capmax,128),self.m)](ui,bits,uc,vals,self.keys,self.values,bad,self.n,cap,capmax,128,num_warps=4)
                self.route.fill_(1);self.used_capacity[0].fill_(cap)
            if_body(flags[i],body)
        def fallback():self.y.copy_(F.linear(x,h.w));self.route.zero_();self.used_capacity.zero_()
        flag=torch.empty((),device=dev,dtype=torch.bool);fallback_flag[(1,)](self.route,bad,flag,num_warps=1);if_body(flag,fallback)
    def execute(self,if_body,warm=False):
        self.head_execute(if_body,warm)
        self.sampler.execute(self.keys,self.values,self.route==1,self.y,lambda:F.linear(self.x,self.head.w),if_body)
        self.route_counts.add_(self.route_ids==self.sampler.route)
        return self.sampler.token
    def run(self,x,seeds,pos):
        if x.shape!=self.x.shape or x.dtype!=self.x.dtype or x.device!=self.x.device:raise ValueError('shape')
        self.x.copy_(x);self.sampler.seeds.copy_(seeds);self.sampler.pos.copy_(pos)
        if self.graph is None:self.execute(lambda pred,body:body() if bool(pred.item()) else None)
        else:self.graph.replay()
        return self.sampler.token
    def mask(self):
        if self.legacy is not None:return self.state['mask']
        out=torch.empty((self.m,self.n),device=self.x.device,dtype=torch.bool)
        k.materialize_mask[(tr.cdiv(self.n,256),self.m)](self.state['membership'],out,self.n,256,num_warps=4);return out
    def head_output(self):
        if int(self.route.item())==0:return self.y.clone()
        out=torch.full_like(self.y,-torch.inf);k.scatter[(tr.cdiv(self.capmax,128),self.m)](self.keys,self.values,out,self.n,self.capmax,128,num_warps=4);return out
