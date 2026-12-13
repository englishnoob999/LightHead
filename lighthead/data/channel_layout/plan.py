"""Weight-only channel rankings, layouts and mixed precision reconstruction."""
import math
from dataclasses import dataclass
import torch
from lighthead.quantization.base.quant import fit_quant, weight_bytes
from lighthead.data.norm_weights.basis import scale_vector

SCORES=('norm','rms','max','residual','norm_residual','max_frequency','scale_damage','loo','norm_loo','random')
ORDERS=('original','rms','norm','scale_damage','loo','random')

@torch.inference_mode()
def channel_stats(w, norm, diag, group=128, batch=1024, seed=42):
    """LOO for symmetric maxabs: nonwinner removal leaves scale unchanged;
    winner removal changes scale to runner-up. Exact low-side SSE reduction
    for a single removal (fixed original groups, FP16 scale), no high-side error.
    norm_loo uses norm^2 as a proxy for original activation energy.
    """
    n,d=w.shape; dev=w.device
    if d%group or group<2 or norm.numel()!=d:raise ValueError('invalid group/norm')
    diag=diag.to(dev,dtype=torch.float64);norm=norm.to(dev,dtype=torch.float64).abs()
    proxy=(norm/diag).square().reshape(1,-1,group)
    vals={k:torch.zeros(d,device=dev,dtype=torch.float64) for k in SCORES if k not in ('norm','random')}
    for st in range(0,n,batch):
        x=(w[st:st+batch].double()*diag).reshape(-1,d//group,group)
        q=fit_quant(x.reshape(-1,d),4,group,'max').reshape_as(x);e=(x-q).square()
        vals['rms']+=x.square().sum(0).flatten();vals['max']=torch.maximum(vals['max'],x.abs().amax(0).flatten());vals['residual']+=e.sum(0).flatten();vals['norm_residual']+=(e*proxy).sum(0).flatten()
        top,idx=x.abs().topk(2,dim=-1);ix=idx[...,:1];mask=torch.zeros_like(x,dtype=torch.bool).scatter_(-1,ix,True)
        vals['max_frequency']+=mask.sum(0).flatten()
        s0=(top[...,0]/7).half().double().clamp_min(2**-24);s1=(top[...,1]/7).half().double().clamp_min(2**-24)
        damage=(s0.square()-s1.square()).clamp_min(0)
        vals['scale_damage']+=(mask*damage[...,None]).sum(0).flatten()
        q1=(x/s1[...,None]).round().clamp(-7,7)*s1[...,None]
        e1=(x-q1).square().masked_fill(mask,0)
        # add own SSE for every nonwinner; replace winner score with exact total gain.
        for name,old,new in [('loo',e,e1),('norm_loo',e*proxy,e1*proxy)]:
            gain=old.sum(-1)-new.sum(-1)
            z=torch.where(mask,gain[...,None],old)
            vals[name]+=z.sum(0).flatten()
    for k in ('rms','residual','norm_residual'):vals[k]=(vals[k]/n).sqrt()
    vals['norm']=norm;vals['random']=torch.rand(d,generator=torch.Generator().manual_seed(seed),dtype=torch.float64).to(dev)
    return {k:v.cpu() for k,v in vals.items()}

@dataclass
class Layout:
    perm: torch.Tensor
    diag: torch.Tensor
    high_count: int
    group: int
    align: int
    low_bits: int
    high_bits: int
    mode: str
    @property
    def d(self):return len(self.perm)
    def branches(self):
        for name,lo,hi,b in [('low',0,self.d-self.high_count,self.low_bits),('high',self.d-self.high_count,self.d,self.high_bits)]:
            if hi>lo:
                k=hi-lo;align=math.lcm(self.group,self.align);pad=((k+align-1)//align)*align
                yield name,lo,hi,b,pad
    def weight_bytes(self,n):
        return sum(n*k*2 if b==16 else weight_bytes(n,k,b,self.group,self.mode.startswith('affine') and name=='low') for name,lo,hi,b,k in self.branches())
    def validate(self):
        if self.perm.dtype!=torch.long or not torch.equal(self.perm.cpu().sort().values,torch.arange(self.d)):raise ValueError('invalid permutation')
        if self.diag.shape!=(self.d,) or not torch.isfinite(self.diag).all() or (self.diag<=0).any():raise ValueError('bad diagonal')
        if not 0<=self.high_count<self.d or min(self.group,self.align)<1 or self.low_bits not in (3,4,5,6,7,8) or self.high_bits not in (6,8,16) or self.mode not in ('max','l2','affine','affine_l2'):raise ValueError('bad layout')
        return self

def layout(asset,domain,order,select,count,low_bits,high_bits,group,align,mode,device):
    stats=asset['stats'][domain];d=len(asset['diags'][domain]);ids=torch.arange(d)
    if not 0<=count<d:raise ValueError('bad count')
    high=stats[select].argsort(descending=True,stable=True)[:count];mask=torch.ones(d,dtype=torch.bool);mask[high]=False
    order_ids=ids if order=='original' else stats[order].argsort(descending=True,stable=True)
    # Both branches contiguous; when order=original preserve relative channel order.
    perm=torch.cat((order_ids[mask[order_ids]],order_ids[~mask[order_ids]]))
    return Layout(perm.to(device),asset['diags'][domain].to(device,dtype=torch.float64)[perm.to(device)],count,group,align,low_bits,high_bits,mode).validate()

def pad(x,k):return torch.nn.functional.pad(x,(0,k-x.shape[-1])) if x.shape[-1]!=k else x

def inputs(h,l):
    """Original is never changed. Exact transformed input and actual FP16 cast."""
    orig=h.clone();p=orig.double().index_select(-1,l.perm)/l.diag
    return orig,[(pad(p[:,lo:hi],k),pad(p[:,lo:hi],k).half()) for _,lo,hi,_,k in l.branches()]

def weight_branch(w,l,branch):
    _,lo,hi,_,k=branch
    return pad(w.double().index_select(-1,l.perm[lo:hi])*l.diag[lo:hi],k)

def quant_branch(x,l,branch,grid=9,iters=3):
    name,_,_,b,_=branch
    if b==16:return x.half().double()
    return fit_quant(x,b,l.group,l.mode if name=='low' else 'max',grid=grid,iters=iters)

def groupnorm(x,g):return x.reshape(len(x),-1,g).norm(dim=-1)
def metadata(x,q,g):
    """Cover both exact decoded scale*code and FP16 dequantized operand."""
    qh=q.half().double();r=torch.maximum((x-q).abs(),(x-qh).abs());qn=torch.maximum(q.abs(),qh.abs())
    return groupnorm(r,g),groupnorm(qn,g)

def ideal_and_bound(w,h,l,grid=9,iters=3):
    orig,hs=inputs(h,l);center=torch.zeros((len(h),len(w)),device=h.device,dtype=torch.float64);rad=torch.zeros_like(center);sse=0.
    for br,(exact,used) in zip(l.branches(),hs):
        _,lo,hi,_,k=br;x=weight_branch(w,l,br);q=quant_branch(x,l,br,grid,iters);rn,qn=metadata(x,q,l.group)
        center+=used.double()@q.T;rad+=groupnorm(exact,l.group)@rn.T+groupnorm(exact-used.double(),l.group)@qn.T
        sse+=float(((x-q)[:,:hi-lo]/l.diag[lo:hi]).square().sum())
    return center,rad,sse
