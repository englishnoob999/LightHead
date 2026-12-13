"""FP64 offline envelopes for structured random orthogonal projections.
W is stored [vocab, hidden], so rotate W and h on the right by the same P.
P = random signs * normalized Walsh-Hadamard * random permutation.
Not Haar distributed. No full dense matrix or GPU inference patch required.
"""
import math
import torch


def rotation_params(d, seed, device, kind="hadamard"):
    if kind=="haar":
        gen=torch.Generator().manual_seed(seed)
        a=torch.randn(d,d,generator=gen,dtype=torch.float64).to(device)
        q,r=torch.linalg.qr(a)
        return q*torch.where(r.diag()>=0,1.,-1.)
    if kind!="hadamard":raise ValueError("unknown rotation")
    if d<1 or d&(d-1): raise ValueError('Hadamard requires power-of-two hidden size')
    gen=torch.Generator().manual_seed(seed)
    signs=(torch.randint(0,2,(d,),generator=gen)*2-1).to(device,dtype=torch.float64)
    perm=torch.randperm(d,generator=gen).to(device)
    return signs,perm


def rotation_defect(params):
    if not isinstance(params,torch.Tensor):return 0.
    return float((params.T@params-torch.eye(len(params),device=params.device,dtype=params.dtype)).norm())


def rotate(x, params):
    if isinstance(params,torch.Tensor):return x@params
    signs,perm=params; d=x.shape[-1]
    y=x*signs
    step=1
    while step<d:
        z=y.reshape(*x.shape[:-1],-1,2,step)
        a,b=z.unbind(-2)
        y=torch.stack((a+b,a-b),dim=-2).reshape_as(x)
        step*=2
    return (y/math.sqrt(d)).index_select(-1,perm)


def quantize(w,bits,g):
    if not 2<=bits<=8 or w.shape[-1]%g:raise ValueError('invalid quantization spec')
    x=w.reshape(len(w),-1,g); qm=(1<<(bits-1))-1
    scale=(x.abs().amax(-1)/qm).half().double()
    q=(x/torch.where(scale>0,scale,1.)[...,None]).round().clamp(-qm,qm)*scale[...,None]
    return q.reshape_as(w)


def group_radius(h,res,g):
    d=h.shape[-1]
    if d%g:raise ValueError('group must divide hidden size')
    return h.reshape(len(h),-1,g).norm(dim=-1)@res.reshape(len(res),-1,g).norm(dim=-1).T


def projected(hp,wp,rank,g):
    # Store the selected coefficients in FP16, and explicitly account for
    # rounding of stored coefficients as well as the omitted coordinates.
    a=wp[:,:rank].half().double(); pred=hp[:,:rank]@a.T
    rem=wp.clone();rem[:,:rank]-=a
    rad=group_radius(hp,rem,g)
    return pred,rad


def envelopes(h,w,hp,wp,params,ranks,specs,proj_group,correction_specs,defect=0.):
    # All returned radii bound mathematical dot-product error, before stock
    # arithmetic/FP16 output rounding. Full rotation is orthogonal in reals.
    hn=h.norm(dim=1);rot_err=defect*hn[:,None]*w.norm(dim=1)[None]
    for r in ranks:
        p,e=projected(hp,wp,r,proj_group)
        yield f'random_proj_r{r}_g{proj_group}',p,e+rot_err,2*len(w)*r
    for bits,g in specs:
        for name,x,y in [('direct',h,w),('rotated',hp,wp)]:
            q=quantize(y,bits,g); res=y-q; p=x@q.T;e=group_radius(x,res,g)
            nbytes=len(w)*(w.shape[-1]*bits/8+2*(w.shape[-1]//g))
            base_err=rot_err if name=='rotated' else 0.
            yield f'{name}_int{bits}_g{g}',p,e+base_err,nbytes
            if (bits,g) not in correction_specs:continue
            # Rotate the original quantization residual; rotated base already
            # uses rotated coordinates. Correct selected coordinates only.
            rp=rotate(res,params) if name=='direct' else res
            for r in ranks:
                cp,ce=projected(hp,rp,r,proj_group)
                correction_err=rot_err if name=='rotated' else defect*hn[:,None]*res.norm(dim=1)[None]
                yield f'{name}_int{bits}_g{g}_resproj_r{r}',p+cp,ce+correction_err,nbytes+2*len(w)*r
