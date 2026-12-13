"""Data-free residual encodings. CPU testable; no captured activations in fitting."""
import torch
from lighthead.quantization.base.quant import fit_quant

def pack(c,b):
    if b not in (1,2) or c.shape[-1]%(8//b):raise ValueError('packing alignment')
    x=c.to(torch.int32).reshape(*c.shape[:-1],-1,8//b)
    shift=torch.arange(8//b,device=c.device)*b
    return (x<<shift).sum(-1).to(torch.uint8).contiguous()

def unpack(p,b):
    shift=torch.arange(8//b,device=p.device)*b
    return ((p.int()[...,None]>>shift)&((1<<b)-1)).flatten(-2)

def fit_plane(e,g,b,gamma):
    x=e.reshape(len(e),-1,g);a=gamma.reshape(1,-1,g).double().square();qm=(1<<b)-1
    init=(x.abs()*a).sum(-1)/a.sum(-1).clamp_min(1e-100)
    init=torch.where(a.sum(-1)>0,init,x.abs().mean(-1))
    def evaluate(s):
        s=s.clamp(2**-24,65504).half().double();c=((x/s[...,None]+qm)/2).round().clamp(0,qm).int();v=(2*c-qm)*s[...,None];err=((x-v).square()*a).sum(-1);return s,c,v,err
    if b==1:best=evaluate(init)
    else:
        best=evaluate(init/2)
        for f in (.25,.35,.45,.6,.8,1.):
            z=evaluate(init*f);take=z[-1]<best[-1];best=tuple(torch.where(take[...,None] if t.ndim==3 else take,t,u) for t,u in zip(z,best))
        for _ in range(3):
            q=2*best[1]-qm;z=evaluate((a*x*q).sum(-1)/(a*q.square()).sum(-1).clamp_min(1e-100));take=z[-1]<best[-1];best=tuple(torch.where(take[...,None] if t.ndim==3 else take,t,u) for t,u in zip(z,best))
    s,c,v,_=best;return pack(c.flatten(1),b),s.half(),v.flatten(1)

def nested6(w,g,grid,iters):
    """Signed INT6 split into centered prefix plus two sign planes. Same FP16 scale."""
    q,s,c=fit_quant(w,6,g,'l2',grid=grid,iters=iters,return_codes=True)
    u=c+32;prefix=(u>>2)-8;sc=(s.float()*4).half()
    if not torch.equal(sc.double(),s.double()*4):raise ValueError('nested prefix scale overflow')
    sfull=s.double().repeat_interleave(g,1);base=prefix.double()*4*sfull;bias=1.5*sfull
    p1=(u>>1)&1;p2=u&1
    return q,prefix,sc,base,bias,[(pack(p1,1),s,1.,(2*p1-1)*sfull),(pack(p2,1),s,.5,(2*p2-1)*sfull*.5)]

def up32(t):
    z=t.float();return torch.nextafter(z,torch.full_like(z,float('inf')))
