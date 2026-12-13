"""Diagnostic geometric envelopes; FP64 arithmetic and conditional FP32 stock model.
No claims about opaque stock CUDA arithmetic. Each upper is checked against every
captured stock row. All projection bases may be approximate: the actual remaining
residual is measured, not inferred from singular values.
"""
import torch


def gamma(n, u=2.**-24):
    return n*u/(1-n*u)


def endpoints(z, r, slack):
    # Monotone FP16 RN endpoints. Slack covers FP64 metadata/evaluation roundoff
    # in this diagnostic; not a verified directed-rounding implementation.
    return (z-r-slack).half().double(), (z+r+slack).half().double()


def cluster_geometry(w, center, axis, h, groups, ranks, depth, global_bases=None, residual_specs=()):
    """w [C,B,D], center/axis [C,D], h [Q,D], all float64.
    Returns [Q,C,B] lower and row-wise uppers; expanded cluster-only envelopes
    repeat the same upper for every member. No reference logits used here.
    """
    c,b,d=w.shape; q=len(h)
    if any(d%g for g in groups): raise ValueError('group size must divide hidden dimension')
    wn=w.norm(dim=-1); hn=h.norm(dim=-1); normprod=hn[:,None,None]*wn[None]
    referr=gamma(depth)*normprod
    # Safety padding also covers FP64 dot products and half-boundary conversion.
    slack=1e-9*(1+normprod)
    z=(h@w.reshape(c*b,d).T).reshape(q,c,b)
    lower, exact_upper=endpoints(z,referr,slack)
    # An independently evaluated native FP16 row could have its own accumulation
    # error; lower here models an FP64-based interval, NOT native-subset equality.
    out={}
    def put(name,base,rad,cluster=False):
        u=base+rad+referr+slack
        if cluster:u=u.amax(dim=-1,keepdim=True).expand(-1,-1,b)
        out[name]=u.half().double()
    def ball(name,center):
        rr=w-center[:,None,:]; base=(h@center.T)[:,:,None]
        put(name,base,hn[:,None,None]*rr.norm(dim=-1).amax(-1)[None,:,None],True)
        return rr,base
    r,base=ball('ball_mean',center)
    # Scale the normalized asset center by mean projection of the actual rows.
    axis=axis/axis.norm(dim=-1,keepdim=True).clamp_min(1e-100)
    a2=axis.square().sum(-1)
    coeff=(w*axis[:,None]).sum(-1)/a2[:,None]
    sc=axis*coeff.mean(-1,keepdim=True)
    ball('ball_spherical_scaled',sc)
    # Axial interval plus orthogonal residual; compensate imperfect orthogonality
    # explicitly by projecting both h and w onto the computed axis.
    hp=h@axis.T
    orth_h=(hn[:,None].square()-hp.square()/a2[None]).clamp_min(0).sqrt()
    # Avoid cancellation underestimating the perpendicular norm.
    orth_h=orth_h+1e-6*hn[:,None]
    orth_w=w-coeff[:,:,None]*axis[:,None]
    axial=hp[:,:,None]*coeff[None]
    put('axial_row',axial,orth_h[:,:,None]*orth_w.norm(dim=-1)[None])
    put('axial_cluster',axial,orth_h[:,:,None]*orth_w.norm(dim=-1).amax(-1)[None,:,None],True)
    # Spherical cap (cone) envelope. Cap cosine is rounded toward a wider
    # cap, query cosine toward the axis. Monotonic support in these quantities.
    # Zero weights/query use the conservative unrestricted cosine instead.
    cosw=(coeff*a2.sqrt()[:,None]/wn.clamp_min(1e-100)).clamp(-1,1)
    cap=(cosw.amin(-1)-1e-9).clamp(-1,1)
    t=(hp/(hn[:,None].clamp_min(1e-100)*a2.sqrt()[None])+1e-9).clamp(-1,1)
    cosmax=torch.where(t>=cap[None],1.,cap[None]*t+((1-cap[None].square()).clamp_min(0)*(1-t.square()).clamp_min(0)).sqrt())
    cosmax=(cosmax+1e-7).clamp(max=1)
    put('cone',cosmax[:,:,None]*normprod,0.,True)
    # Axis-aligned interval box, exact support of enclosing box in real arithmetic.
    mid=(r.amax(1)+r.amin(1))/2; rad=(r.amax(1)-r.amin(1))/2
    put('box',base+(h@mid.T)[:,:,None],(h.abs()@rad.T)[:,:,None],True)
    for g in groups:
        rn=r.reshape(c,b,d//g,g).norm(dim=-1); hh=h.reshape(q,d//g,g).norm(dim=-1)
        er=(hh@rn.reshape(c*b,-1).T).reshape(q,c,b)
        put(f'group{g}_row',base,er)
        put(f'group{g}_cluster',base,(hh@rn.amax(1).T)[:,:,None],True)
    # Local PCA: small BxB Gram eigendecomposition. Use top eigenvectors U,
    # basis U^T R, and explicitly measured R-U(U^T R). No SVD rank assumption.
    if ranks:
        _,u=torch.linalg.eigh(r@r.transpose(-1,-2))
        for rank in ranks:
            if not 1<=rank<=b: raise ValueError('local rank must be <= cluster size')
            v=u[:,:,-rank:]; basis=v.transpose(1,2)@r
            rem=r-v@basis
            proj=(h@basis.reshape(c*rank,d).T).reshape(q,c,rank)
            pred=base+torch.einsum('qcr,cbr->qcb',proj,v)
            put(f'local_pca{rank}_row',pred,hn[:,None,None]*rem.norm(dim=-1)[None])
    # Global shared projection. Basis need not be orthogonal for validity;
    # the explicit reconstruction residual includes any approximation error.
    for rank,basis in (global_bases or {}).items():
        a=r@basis.T; rem=r-a@basis
        pred=base+torch.einsum('qr,cbr->qcb',h@basis.T,a)
        put(f'global_pca{rank}_row',pred,hn[:,None,None]*rem.norm(dim=-1)[None])
    # Candidate-limited quantized residual refinement diagnostic. Simulate the
    # projection for all rows offline, but report the survivors after the
    # previous geometry stage separately. This is not Humming quantization.
    for bits,g in residual_specs:
        if bits not in (4,8) or d%g:raise ValueError('invalid residual spec')
        rg=r.reshape(c,b,d//g,g);qmax=(1<<(bits-1))-1
        scale=(rg.abs().amax(-1)/qmax).half().double()
        codes=(rg/torch.where(scale>0,scale,1.)[...,None]).round().clamp(-qmax,qmax)
        rq=codes*scale[...,None];rem=rg-rq
        pred=base+(h@rq.reshape(c*b,d).T).reshape(q,c,b)
        hh=h.reshape(q,d//g,g).norm(dim=-1)
        er=(hh@rem.norm(dim=-1).reshape(c*b,-1).T).reshape(q,c,b)
        put(f'residual_int{bits}_g{g}_row',pred,er)
    # Intersection is still an upper bound if each constituent is valid.
    basic=[v for k,v in out.items() if 'pca' not in k and 'residual_int' not in k]
    out['hybrid_geometry']=torch.stack(basic).amin(0)
    for name in list(out):
        if name.startswith(('local_pca','global_pca','residual_int')):
            out['geometry_plus_'+name]=torch.minimum(out['hybrid_geometry'],out[name])
    out['hybrid_all']=torch.stack(list(out.values())).amin(0)
    return lower,exact_upper,out, z
