"""Diagnostic initial interval audit using the exact existing outward-rounding kernel.
No new arithmetic model and no changes to the runtime certificate.
This checks enclosure of native outputs, not a proof of Humming internals.
"""
CONTRACT='directed_interval_fp32_rn_no_extra_k_splits'

class InitialAudit:
    def __init__(self,head,x,stock):
        import torch,triton as tr
        m,d=x.shape;n=head.n;dev=x.device
        self.head=head;self.m=m;self.stock=torch.empty((m,n),device=dev,dtype=torch.float32)
        self.an=torch.empty((m,head.ng),device=dev,dtype=torch.float32)
        self.bad=torch.zeros(1,device=dev,dtype=torch.int32)
        self.zl=torch.empty_like(self.stock);self.zh=torch.empty_like(self.stock);self.lo=torch.empty_like(self.stock);self.hi=torch.empty_like(self.stock)
        # All rows marked seed ONLY in this diagnostic: initial_emit still writes all
        # intervals, but skips list emission. Actual seed and candidate path is untouched.
        self.sm=torch.ones((m,n),device=dev,dtype=torch.bool);self.t=torch.zeros(m,device=dev,dtype=torch.float32)
        self.ids=torch.empty((m,n),device=dev,dtype=torch.int32);self.count=torch.zeros(m,device=dev,dtype=torch.int32)

        self.reset(x,stock)

    def reset(self,x,stock):
        import torch,triton as tr
        from lighthead.bounds.directed.head import norm
        from lighthead.core.metadata.kernels import group_norm
        h=self.head;m,d=x.shape;n=h.n
        if m!=self.m or x.dtype!=torch.float16 or d!=h.d or stock.shape!=(m,n) or stock.dtype!=torch.float16 or not bool(torch.isfinite(stock).all()):raise RuntimeError('invalid initial audit reference')
        self.stock.copy_(stock);self.hn=norm(x);self.bad.zero_()
        group_norm[(h.ng,m)](x,h.inv_diag,h.group_ids,self.an,self.bad,d,h.ng,h.group_width,tr.next_power_of_2(h.group_width),num_warps=4,enable_fp_fusion=False)
        if self.bad.item()!=0:raise RuntimeError('invalid audit group norm')

    def check(self,y,stats=False):
        import torch,triton as tr
        from lighthead.bounds.screening.kernels import initial_emit
        h=self.head;n=h.n;m=self.m
        if y.dtype!=torch.float16 or y.ndim!=2 or y.shape[0]!=m or y.shape[1]<n:raise ValueError('unexpected approximate output contract')
        y=y[:,:n].contiguous();self.bad.zero_();self.count.zero_()
        initial_emit[(tr.cdiv(n,64),m)](y,h.qn,h.wn,h.r0,self.an,self.hn,self.zl,self.zh,self.lo,self.hi,self.sm,self.t,self.ids,self.count,self.bad,n,h.ng,tr.next_power_of_2(h.ng),h.acc,64,False,num_warps=4,enable_fp_fusion=False)
        z=self.stock;bad=int(((z<self.lo)|(z>self.hi)|~torch.isfinite(self.lo)|~torch.isfinite(self.hi)|~torch.isfinite(y)|(self.lo>self.hi)).sum().item())
        r=dict(initial_bound_bad=bad,initial_meta_bad=int(self.bad.item()!=0),tested_values=z.numel())
        if stats and not bad and not r['initial_meta_bad']:
            # Diagnostic: error relative to the actual outward-rounded stock
            # interval, using directional distance to its endpoint. Not gamma or
            # a safety factor, and never used to decide the runtime threshold.
            f=y.float();err=(f-z).abs();rad=torch.where(z>=f,self.hi-f,f-self.lo)
            ratio=torch.where(err==0,0.,err/rad.clamp_min(torch.finfo(torch.float32).tiny))
            r.update(stock_abs_max=float(err.max()),stock_abs_mean=float(err.mean()),stock_interval_ratio_max=float(ratio.max()))
        return r


def clean(r):return r['initial_bound_bad']==0 and r['initial_meta_bad']==0


def check_input(head,x,y,stock=None):
    import torch.nn.functional as F
    if stock is None:stock=F.linear(x,head.w)
    return InitialAudit(head,x,stock).check(y)
