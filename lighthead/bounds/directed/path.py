"""Union only. Independent interval bit certificate or empirical qualification."""
import torch
import torch.nn.functional as F
import triton as tr
from lighthead.core.batch.path import BatchPath
from lighthead.core.batch.kernels import scatter_selected
from .kernels import native_rows

class StrictPath(BatchPath):
    def __init__(self,head,x,caps,seed_count,policy,graph):
        self.policy=policy
        super().__init__(head,x,'union',caps,{c:x.shape[0] for c in caps},seed_count,graph)
    def execute(self,if_body,warm=False):
        x=self.x;h=self.head;s=h.candidates(x,self.seed_cap,self.seed_count);self.state=s;mask=s['mask']
        self.y.fill_(-torch.inf);self.route.zero_();self.used_capacity.zero_()
        bad=torch.zeros(1,device=x.device,dtype=torch.int32);self.bad=bad
        ui,uc=self.compact(mask.any(0),max(self.native));ub=self.bucket(uc,self.native);good=s['ok']&~self.force
        for cap in self.native:
            def body(cap=cap):
                vals=F.linear(x,self.gather(ui,uc,cap,bad))
                if self.policy=='interval':
                    native_rows[(cap,self.m)](x,h.w,h.wn,s['hn'],ui,uc,mask,vals,bad,bad,bad,self.n,self.d,cap,h.acc,tr.next_power_of_2(self.d),False,True,num_warps=4,enable_fp_fusion=False)
                scatter_selected[(tr.cdiv(cap,128),self.m)](ui,uc,vals,mask,self.y,bad,self.n,cap,self.m,128)
                self.route.fill_(1);self.used_capacity[0].fill_(cap)
            if_body(good&(ub==cap),body)
        def fallback():
            self.y.copy_(F.linear(x,h.w));self.route.zero_();self.used_capacity.zero_()
        if_body((self.route==0)|(bad[0]!=0)|~good,fallback)
        return self.y
