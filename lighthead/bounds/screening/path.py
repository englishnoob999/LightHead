"""Qualified native union + optional sparse output (not a live sampler)."""
import torch
import torch.nn.functional as F
import triton as tr
from lighthead.bounds.directed.path import StrictPath
from lighthead.bounds.directed.kernels import native_rows
from lighthead.core.batch.kernels import scatter_selected
from lighthead.kernels.final_pack.kernels import pack_final
from .kernels import sparse_store,union_compact,route_plan,fallback_flag

class OptimizedPath(StrictPath):
    def __init__(self,head,x,caps,seed_count,policy,graph,output_mode='dense'):
        self.output_mode=output_mode;self.capmax=max(caps)
        self.sparse_vals=torch.empty((x.shape[0],self.capmax),device=x.device,dtype=x.dtype) if output_mode=='sparse' else None
        super().__init__(head,x,caps,seed_count,policy,graph)
    def execute(self,if_body,warm=False):
        x=self.x;h=self.head;s=h.candidates(x,self.seed_cap,self.seed_count);self.state=s;mask=s['mask']
        if self.output_mode=='dense':self.y.fill_(-torch.inf)
        self.route.zero_();self.used_capacity.zero_();bad=torch.zeros(1,device=x.device,dtype=torch.int32);self.bad=bad
        capmax=self.capmax
        fast_route=h.pipeline in ('validated','optimized','weighted')
        if self.m==1:
            ui=torch.empty(capmax,device=x.device,dtype=torch.int32);uc=torch.zeros(1,device=x.device,dtype=torch.int32)
            pack_final[(tr.cdiv(capmax,128),)](s['seed'],s['terminal_lists'][0],s['terminal'],mask,ui,uc,bad,self.n,self.seed_count,capmax,128,num_warps=4)
        elif fast_route:
            ui=torch.empty(capmax,device=x.device,dtype=torch.int32);uc=torch.zeros(1,device=x.device,dtype=torch.int32)
            union_compact[(tr.cdiv(self.n,256),)](mask,ui,uc,bad,self.n,self.m,tr.next_power_of_2(self.m),capmax,256,num_warps=4)
        else:ui,uc=self.compact(mask.any(0),capmax)
        self.packed_ids=ui;self.packed_count=uc
        if fast_route:
            flags=torch.empty(len(self.native),device=x.device,dtype=torch.bool)
            route_plan[(1,)](uc,s['ok'],self.force,bad,flags,self.n,tuple(self.native),num_warps=1)
        else:ub=self.bucket(uc.reshape(()),self.native);good=s['ok']&~self.force&(bad[0]==0)
        for i,cap in enumerate(self.native):
            def body(cap=cap):
                vals=F.linear(x,self.gather(ui,uc,cap,bad))
                if self.policy=='interval':
                    native_rows[(cap,self.m)](x,h.w,h.wn,s['hn'],ui,uc,mask,vals,bad,bad,bad,self.n,self.d,cap,h.acc,tr.next_power_of_2(self.d),False,True,num_warps=4,enable_fp_fusion=False)
                if self.output_mode=='dense':
                    scatter_selected[(tr.cdiv(cap,128),self.m)](ui,uc,vals,mask,self.y,bad,self.n,cap,self.m,128)
                else:
                    sparse_store[(tr.cdiv(cap,128),self.m)](ui,uc,vals,mask,self.sparse_vals,bad,self.n,cap,capmax,128,num_warps=4)
                self.route.fill_(1);self.used_capacity[0].fill_(cap)
            if_body(flags[i] if fast_route else good&(ub==cap),body)
        def fallback():
            self.y.copy_(F.linear(x,h.w));self.route.zero_();self.used_capacity.zero_()
        if fast_route:
            flag=torch.empty((),device=x.device,dtype=torch.bool)
            fallback_flag[(1,)](self.route,bad,flag,num_warps=1);if_body(flag,fallback)
        else:if_body((self.route==0)|(bad[0]!=0)|~good,fallback)
        return self.y
    def run(self,x):
        # Audit-only dense reconstruction, deliberately outside timed graph.
        out=super().run(x)
        if self.output_mode=='sparse' and int(self.route.item())==1:
            cap=int(self.used_capacity[0].item());self.y.fill_(-torch.inf)
            scatter_selected[(tr.cdiv(cap,128),self.m)](self.packed_ids,self.packed_count,self.sparse_vals[:,:cap].contiguous(),self.state['mask'],self.y,self.bad,self.n,cap,self.m,128)
        return out
