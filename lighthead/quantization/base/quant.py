"""Explicit reconstructed weights and envelopes (offline FP64). W is [N,K]."""
import math
import torch
from lighthead.quantization.projection.projection import group_radius


def fit_quant(w,bits,g,method='max',importance=None,grid=9,iters=3,mask=None,return_codes=False,bound_subgroup=None,bound_importance=None,*,memory_guard=None):
    """FP16 scales, symmetric [-qmax,qmax] or affine unsigned codes.
    Choose best evaluated scale, including the initial absmax/minmax. For
    affine search, zero point is an integer per group. Not a global optimum.
    Masked entries are quantized to zero and stored separately as original FP16.
    """
    if w.ndim!=2 or w.shape[1]%g or not 2<=bits<=8:raise ValueError('quant spec')
    x=w.reshape(len(w),-1,g);active=torch.ones_like(x,dtype=torch.bool) if mask is None else ~mask.reshape_as(x)
    x=x.masked_fill(~active,0.)
    wt=torch.ones((1,x.shape[1],g),device=w.device,dtype=w.dtype) if importance is None else importance.reshape(1,-1,g).to(w)
    if bound_subgroup is not None:
        if g%bound_subgroup or bound_importance is None:raise ValueError('invalid bound objective')
        bw=bound_importance.to(w).reshape(1,x.shape[1],g//bound_subgroup)
    affine=method.startswith('affine');opt=method!='max' and method!='affine'
    qm=(1<<bits)-1 if affine else (1<<(bits-1))-1
    mn=x.amin(-1).clamp(max=0);mx=x.amax(-1).clamp(min=0)
    initial=(mx-mn)/qm if affine else x.abs().amax(-1)/qm
    def eval_scale(s,z=None):
        # Between trials all rejected candidate temporaries are dead. The
        # retained best scale/codes are still live and cannot be reclaimed.
        if memory_guard is not None:memory_guard.checkpoint()
        s=s.half().double().clamp_min(2.**-24)
        if affine:
            if z is None:z=(-mn/s).round().clamp(0,qm)
            c=(x/s[...,None]+z[...,None]).round().clamp(0,qm)-z[...,None]
        else:c=(x/s[...,None]).round().clamp(-qm,qm);z=torch.zeros_like(s)
        c=c.masked_fill(~active,0.)
        q=c*s[...,None]
        if bound_subgroup is None:err=((x-q).square()*wt).sum(-1)
        else:err=((x-q).reshape(len(w),-1,g//bound_subgroup,bound_subgroup).norm(dim=-1)*bw).sum(-1)
        return q,s,z,c,err
    best=eval_scale(initial)
    def update(new):
        nonlocal best
        take=new[-1]<best[-1]
        best=tuple(torch.where(take[...,None] if u.ndim==3 else take,u,v) for u,v in zip(new,best))
    if opt:
        for f in torch.linspace(.35,1.15,grid,dtype=torch.float64).tolist():
            update(eval_scale(initial*f))
        # Coordinate descent with fixed integer assignments; scale is rounded
        # to the actual stored FP16 value, then codes are reassigned.
        for _ in range(iters):
            c=best[3];ww=wt
            if bound_subgroup is not None:
                norms=(x-best[0]).reshape(len(w),-1,g//bound_subgroup,bound_subgroup).norm(dim=-1)
                ww=(bw/norms.clamp_min(1e-12)).repeat_interleave(bound_subgroup,-1)
            den=(ww*c.square()).sum(-1);s=(ww*x*c).sum(-1)/den.clamp_min(1e-100)
            s=torch.where(den>0,s,best[1]);update(eval_scale(s,best[2] if affine else None))
            if affine:
                for dz in (-1,1):update(eval_scale(best[1],(best[2]+dz).clamp(0,qm)))
    if return_codes:
        return best[0].reshape_as(w),best[1].half(),best[3].reshape_as(w).to(torch.int32)
    return best[0].reshape_as(w)


def diagonal(hcal,wstat,alpha,kind):
    rms=hcal.square().mean(0).sqrt().clamp_min(1e-8)
    z=rms if kind=='act' else rms/wstat.clamp_min(1e-8)
    z=(z/z.log().mean().exp()).pow(alpha).clamp(.125,8.)
    return z.half().double()


def channels(hcal,wstat,kind):
    h=hcal.square().mean(0).sqrt()
    score=h if kind=='act' else h*wstat
    return score.argsort(descending=True)


def envelope(h,w,q,bg,diag=None):
    # q denotes decoded weight in the transformed domain if diag is provided.
    # Compute both coordinate systems; minimum is valid since both bound same error.
    if diag is None:
        res=w-q
        return h@q.T,group_radius(h,res,bg),res
    hp=h/diag;wp=w*diag
    res=wp-q;orig=w-q/diag
    p=hp@q.T
    return p,torch.minimum(group_radius(hp,res,bg),group_radius(h,orig,bg)),orig


def sparse_quant(w,g,k,kind,grid,iters):
    x=w.reshape(len(w),-1,g)
    if not 0<k<g:raise ValueError('outliers must be less than group size')
    q0=fit_quant(w,4,g,'l2',grid=grid,iters=iters)
    score=x.abs() if kind=='abs' else (w-q0).abs().reshape_as(x)
    mask=torch.zeros_like(x,dtype=torch.bool).scatter_(-1,score.topk(k,dim=-1).indices,True).reshape_as(w)
    q=fit_quant(w,4,g,'l2',grid=grid,iters=iters,mask=mask)
    return torch.where(mask,w,q)


def weight_bytes(n,d,b,g,affine=False):
    return n*(d*b/8+2*d/g+(d/g if affine else 0))


def variants(a,h,w,hcal,wstat):
    n,d=w.shape
    def emit(name,q,g,b,nb,diag=None,bs=None,perm=None):
        hh,ww=(h,w) if perm is None else (h[:,perm],w[:,perm])
        groups=a.bound_groups if bs is None else bs
        if diag is None:
            res=ww-q;p=hh@q.T
        else:
            hp=hh/diag;wp=ww*diag;trans_res=wp-q;res=ww-q/diag;p=hp@q.T
        sse=res.square().sum();ss=ww.square().sum()
        extra=0. if diag is None else 1e-9*(hp.norm(dim=1)[:,None]*wp.norm(dim=1)[None])
        for bg in groups:
            e=group_radius(hh,res,bg)
            if diag is not None:e=torch.minimum(e,group_radius(hp,trans_res,bg))
            yield name+f'_b{bg}',p,e+extra,nb,n*(d//bg)*4*(2 if diag is not None else 1)+4*n,sse,ss
    for g in a.groups:
        for b in a.bits:
            q=fit_quant(w,b,g,'max');yield from emit(f'int{b}_g{g}_max',q,g,b,weight_bytes(n,d,b,g))
            if b!=4:continue
            for mode in ('l2','affine','affine_l2','weighted'):
                imp=hcal.square().mean(0) if mode=='weighted' else None
                q=fit_quant(w,b,g,mode,imp,a.grid,a.iters)
                yield from emit(f'int4_g{g}_{mode}',q,g,b,weight_bytes(n,d,b,g,mode.startswith('affine')))
            for bg in a.bound_groups:
                if bg>=g or g%bg:continue
                imp=hcal.reshape(len(hcal),-1,bg).norm(dim=-1).mean(0)
                q=fit_quant(w,b,g,'bound',grid=a.grid,iters=a.iters,bound_subgroup=bg,bound_importance=imp)
                yield from emit(f'int4_g{g}_boundfit{bg}',q,g,b,weight_bytes(n,d,b,g),bs=[bg])
    g=a.special_group
    for kind in a.diagonal_kinds:
        for alpha in a.alphas:
            dg=diagonal(hcal,wstat,alpha,kind)
            for mode in ('max','l2'):
                q=fit_quant(w*dg,4,g,mode,grid=a.grid,iters=a.iters)
                yield from emit(f'int4_g{g}_diag_{kind}{alpha:g}_{mode}',q,g,4,weight_bytes(n,d,4,g),dg)
    for k in a.outliers:
        for kind in ('abs','residual'):
            q=sparse_quant(w,g,k,kind,a.grid,a.iters)
            # fixed K entries per group, original FP16 + uint8/uint16 local index
            nb=weight_bytes(n,d,4,g)+n*(d//g)*k*(2+(1 if g<=256 else 2))
            yield from emit(f'int4_g{g}_outlier_{kind}{k}',q,g,4,nb)
    for kind in a.channel_kinds:
        perm=channels(hcal,wstat,kind)
        for k in a.channels:
            for high in a.high_bits:
                wp=w[:,perm];tail=fit_quant(wp[:,k:],4,g,'l2',grid=a.grid,iters=a.iters)
                top=wp[:,:k] if high==16 else fit_quant(wp[:,:k],high,g,'max')
                q=torch.cat((top,tail),1)
                nb=weight_bytes(n,d-k,4,g)+(n*k*2 if high==16 else weight_bytes(n,k,high,g))
                yield from emit(f'int4_g{g}_chan_{kind}{k}_hi{high}',q,g,4,nb,perm=perm)
    # Row-specific fixed number of high-precision groups. Choose groups by
    # estimated reduction in expected group Cauchy upper radius, not by raw magnitude.
    counts=getattr(a,'mixed_groups',[])
    if counts:
        q4=fit_quant(w,4,g,'l2',grid=a.grid,iters=a.iters)
        r4=(w-q4).reshape(n,-1,g).norm(dim=-1)
        imp=hcal.reshape(len(hcal),-1,g).norm(dim=-1).mean(0)
        for b in getattr(a,'mixed_bits',[6,8]):
            hi=fit_quant(w,b,g,'max');rh=(w-hi).reshape(n,-1,g).norm(dim=-1)
            score=(r4-rh)*imp
            for k in counts:
                if not 0<k<d//g:raise ValueError('mixed group count must be < groups per row')
                mask=torch.zeros_like(score,dtype=torch.bool).scatter_(1,score.topk(k,dim=1).indices,True)
                q=torch.where(mask.repeat_interleave(g,-1),hi,q4)
                # fixed K high groups, per-row bitmap, same one scale/group
                nb=weight_bytes(n,d,4,g)+n*(k*g*(b-4)/8+math.ceil((d//g)/8))
                yield from emit(f'int4_g{g}_mixed{k}hi{b}',q,g,4,nb)
