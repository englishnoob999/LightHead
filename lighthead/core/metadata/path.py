"""Direct sparse graph using the existing compact sampler/batched sampler sampler, hierarchical seed M1 seed reuse.
Native seed and final shape qualification is empirical, not an all-input proof.
"""
import torch
import torch.nn.functional as F
import triton as tr
from lighthead.core.batch.path import BatchPath
from lighthead.sampling.path import CombinedPath
from lighthead.sampling.sampler import BatchSampler
from lighthead.bounds.screening.kernels import union_compact,route_plan,fallback_flag
from lighthead.kernels.final_pack.kernels import pack_final
from lighthead.bounds.directed.kernels import native_rows
from .kernels import pack_union,pack_m1

class ProgressiveSamplingPath(CombinedPath):
    def __init__(self,head,x,caps,seed_count,policy,layout,p,temp,fp64=False,graph=True,head_only=False):
        self.policy=policy;self.layout=layout;self.capmax=max(caps);m=x.shape[0];n=head.n;dev=x.device
        self.keys=torch.full((m,self.capmax),n,device=dev,dtype=torch.int32);self.values=torch.full((m,self.capmax),-torch.inf,device=dev,dtype=x.dtype)
        self.route_counts=torch.zeros(5,device=dev,dtype=torch.int64);self.route_ids=torch.arange(5,device=dev,dtype=torch.int32)
        self.sampler=BatchSampler(m,n,self.capmax,dev,head.sample_k,p,temp,fp64,dtype=x.dtype)
        self.legacy=True # batched sampler audit API: dense stage snapshots, not compact layout
        self.head_only=head_only
        BatchPath.__init__(self,head,x,'union',caps,{c:m for c in caps},seed_count,graph)
        self.route_counts.zero_()
    def execute(self,if_body,warm=False):
        if self.head_only:return self.head_execute(if_body,warm)
        return super().execute(if_body,warm)
    def head_execute(self,if_body,warm=False):
        x=self.x;h=self.head;dev=x.device;capmax=self.capmax;m=self.m;n=self.n
        s=h.candidates(x,self.seed_cap,self.seed_count);self.state=s;bad=s['bad'].clone();self.bad=bad
        self.route.zero_();self.used_capacity.zero_()
        ui=torch.empty(capmax,device=dev,dtype=torch.int32);uc=torch.zeros(1,device=dev,dtype=torch.int32)
        if m==1:pack_final[(tr.cdiv(capmax,128),)](s['seed'],s['terminal_lists'][0],s['terminal'],s['mask'],ui,uc,bad,n,self.seed_count,capmax,128,num_warps=4)
        else:union_compact[(tr.cdiv(n,256 if m<=16 else 64),)](s['mask'],ui,uc,bad,n,m,tr.next_power_of_2(m),capmax,256 if m<=16 else 64,num_warps=4)
        self.packed_ids=ui;self.packed_count=uc
        flags=torch.empty(len(self.native),device=dev,dtype=torch.bool)
        route_plan[(1,)](uc,s['ok'],self.force,bad,flags,n,tuple(self.native),num_warps=1)
        for i,cap in enumerate(self.native):
            def body(cap=cap):
                # Reuse exact empirically qualified seed logits for M1, as in hierarchical seed.
                if m==1 and self.policy=='qualified':
                    vals=F.linear(x,self.gather(s['terminal_lists'][0],s['terminal'],cap,bad))
                    pack_m1[(tr.cdiv(capmax,128),)](s['seed'],s['seed_values'],s['terminal_lists'][0],s['terminal'],vals,self.keys,self.values,bad,n,self.seed_count,cap,capmax,128,num_warps=4)
                else:
                    vals=F.linear(x,self.gather(ui,uc,cap,bad))
                    if self.policy=='interval':native_rows[(cap,m)](x,h.w,h.wn,s['hn'],ui,uc,s['mask'],vals,bad,bad,bad,n,self.d,cap,h.acc,tr.next_power_of_2(self.d),False,True,num_warps=4,enable_fp_fusion=False)
                    pack_union[(tr.cdiv(capmax,128),m)](ui,uc,vals,s['mask'],self.keys,self.values,bad,n,cap,capmax,128,num_warps=4)
                self.route.fill_(1);self.used_capacity[0].fill_(cap)
            if_body(flags[i],body)
        def fallback():self.y.copy_(F.linear(x,h.w));self.route.zero_();self.used_capacity.zero_()
        flag=torch.empty((),device=dev,dtype=torch.bool);fallback_flag[(1,)](self.route,bad,flag,num_warps=1);if_body(flag,fallback)
