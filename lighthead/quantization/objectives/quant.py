"""Data-free scale selection only. Runtime certificate is still fused residual L2.
All objectives evaluate the envelope of exact scale*code and FP16 dequant.
Hölder objectives use fixed 16-channel subblocks INSIDE quant groups; these
are a proxy, not the actual runtime variable certificate partition.
"""
import math
import torch
from lighthead.quantization.base.quant import fit_quant

P={'norm15':1.5,'norm2':2.,'weighted_l3':3.,'norm243':17/7}
H={'bound2':2.,'bound15':1.5,'bound17':1.7}

def proxy_diag(gamma,sigma,p):
    from lighthead.bounds.holder.holder import lp_diag
    return lp_diag(gamma.double(),sigma.double(),p)

class Objective:
    def __init__(self,gamma,g,name,sigma=None):
        if gamma.ndim!=1 or gamma.numel()%g or not bool(torch.isfinite(gamma).all()):raise ValueError('invalid norm proxy')
        self.name=name;self.g=g;self.d=gamma.numel();self.gamma=gamma.double().abs().reshape(1,-1,g)
        # Same positive factor for every trial in a group; zeros stay zero unless entire group is zero.
        self.gamma=torch.where(self.gamma.amax(-1,keepdim=True)>0,self.gamma,torch.ones_like(self.gamma))
        self.gamma=self.gamma/self.gamma.amax(-1,keepdim=True)
        self.p=P.get(name,2.);self.holder=name in H
        if self.holder:
            if g%16 or sigma is None or sigma.shape!=gamma.shape or not bool(torch.isfinite(sigma).all()):raise ValueError('holder proxy needs finite residual statistics and g divisible by 16')
            p=H[name];self.p=p/(p-1);self.block=16
            D=proxy_diag(gamma,sigma,p).reshape(1,-1,g)
            self.D=D
            self.A=torch.linalg.vector_norm((self.gamma/D).reshape(1,-1,g//16,16),ord=p,dim=-1,keepdim=True)
        else:
            if name not in (*P,'l2'):raise ValueError(name)
            self.D=torch.ones_like(self.gamma) if name=='l2' else self.gamma

    def loss(self,x,q):
        e=torch.maximum((x-q).abs(),(x-q.half().double()).abs())*self.D
        if self.holder:
            e=e.reshape(len(x),-1,self.g//16,16)
            return (torch.linalg.vector_norm(e,ord=self.p,dim=-1,keepdim=True)*self.A).sum((-2,-1))
        return e.pow(self.p).sum(-1)

    def irls(self,x,q):
        # Proposed step from smooth proxy, always accepted using exact envelope loss.
        e=(x-q).abs()*self.D
        ww=self.D.square()*e.clamp_min(1e-10).pow(self.p-2)
        if self.holder:
            norms=torch.linalg.vector_norm(e.reshape(len(x),-1,self.g//16,16),ord=self.p,dim=-1,keepdim=True)
            factor=(self.A*norms.clamp_min(1e-10).pow(1-self.p)).expand(-1,-1,-1,16).reshape_as(e)
            ww=ww*factor
        return ww/ww.amax(-1,keepdim=True).clamp_min(1e-100)


def _select(w,g,obj,baseline_scale,codefn,initial,grid,iters,baseline_codes=None,*,memory_guard=None):
    x=w.double().reshape(len(w),-1,g)
    def evaluate(s,c=None):
        if memory_guard is not None:memory_guard.checkpoint()
        s=s.clamp(2**-24,65504).half().double();c=codefn(x,s) if c is None else c
        q=c*s[...,None];return q,s,c,obj.loss(x,q)
    best=evaluate(baseline_scale.double(),baseline_codes)
    def update(z):
        nonlocal best
        take=z[-1]<best[-1]
        best=tuple(torch.where(take[...,None] if v.ndim==3 else take,u,v) for u,v in zip(z,best))
    for s0 in initial:
        for f in torch.linspace(.35,1.15,grid,dtype=torch.float64).tolist():update(evaluate(s0*f))
    for _ in range(iters):
        c=best[2];ww=obj.irls(x,best[0]);den=(ww*c.square()).sum(-1)
        s=(ww*x*c).sum(-1)/den.clamp_min(1e-100)
        update(evaluate(torch.where(den>0,s,best[1])))
        # Local exploration also works when the IRLS proposal changes code assignments.
        for f in (.96,.99,1.01,1.04):update(evaluate(best[1]*f))
    return best[0].reshape_as(w),best[1].half(),best[2].reshape_as(w).int()


def fit_base(w,bits,g,obj,signed=False,grid=9,iters=3,*,memory_guard=None):
    if w.ndim!=2 or w.shape[1]!=obj.d or obj.g!=g or not 3<=bits<=7 or grid<1 or iters<0:raise ValueError('invalid quant config')
    # Preserve fused residual bit-for-bit in the baseline. For experimental modes the
    # exact legacy candidate is always included in the search.
    q,s,c=fit_quant(w,bits,g,'l2',grid=grid,iters=iters,return_codes=True,memory_guard=memory_guard)
    if obj.name=='l2' and not signed:return q,s,c
    qm=(1<<(bits-1))-1;mn=-qm-int(signed);x=w.reshape(len(w),-1,g)
    scale=torch.maximum(x.amax(-1).clamp_min(0)/qm,-x.amin(-1).clamp_max(0)/(-mn))
    return _select(w,g,obj,s,lambda x,s:(x/s[...,None]).round().clamp(mn,qm),[scale,s.double()],grid,iters,c.reshape_as(x),memory_guard=memory_guard)


def fit_residual(e,g,b,gamma,obj,grid,iters,*,memory_guard=None):
    from lighthead.kernels.native_layers.core import fit_plane,pack,unpack
    if memory_guard is not None:memory_guard.checkpoint()
    packed,s,v=fit_plane(e,g,b,gamma)
    if obj is None:return packed,s,v
    qm=(1<<b)-1;x=e.reshape(len(e),-1,g);c=(2*unpack(packed,b)-qm).reshape_as(x)
    v,s,c=_select(e,g,obj,s,lambda x,s:2*((x/s[...,None]+qm)/2).round().clamp(0,qm)-qm,[s.double(),x.abs().amax(-1)/qm],grid,iters,c,memory_guard=memory_guard)
    return pack((c+qm)//2,b),s,v


def reconstruct(c,s,g):
    if c.ndim!=2 or c.shape[1]%g or s.numel()!=c.shape[0]*(c.shape[1]//g):raise ValueError('bad raw weight/scale shapes')
    return c.double()*s.reshape(len(c),-1).double().repeat_interleave(g,1)
