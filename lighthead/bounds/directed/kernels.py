"""Explicit PTX directed rounding. No approximate sqrt, no empirical eps.
Reduction combiners round outward at every node; FMA disabled at launch.
Only finite FP16 input, FP16 scales, signed integer codes <= 127.
"""
import triton as tr
import triton.language as tl

@tr.jit
def au(a,b):
    return tl.inline_asm_elementwise('add.rp.f32 $0, $1, $2;', constraints='=f,f,f', args=[a,b], dtype=tl.float32,is_pure=True,pack=1)
@tr.jit
def ad(a,b):
    return tl.inline_asm_elementwise('add.rm.f32 $0, $1, $2;', constraints='=f,f,f', args=[a,b], dtype=tl.float32,is_pure=True,pack=1)
@tr.jit
def mu(a,b):
    return tl.inline_asm_elementwise('mul.rp.f32 $0, $1, $2;', constraints='=f,f,f', args=[a,b], dtype=tl.float32,is_pure=True,pack=1)
@tr.jit
def md(a,b):
    return tl.inline_asm_elementwise('mul.rm.f32 $0, $1, $2;', constraints='=f,f,f', args=[a,b], dtype=tl.float32,is_pure=True,pack=1)
@tr.jit
def sq_up(a):
    return tl.inline_asm_elementwise('sqrt.rp.f32 $0, $1;', constraints='=f,f', args=[a], dtype=tl.float32,is_pure=True,pack=1)
@tr.jit
def finite(x):
    return tl.abs(x)<float('inf')
@tr.jit
def norm_rows(X,Y,D:tl.constexpr,B:tl.constexpr):
    r=tl.program_id(0).to(tl.int64); j=tl.arange(0,B)
    x=tl.load(X+r*D+j,j<D,0).to(tl.float32)
    v=sq_up(tl.reduce(mu(x,x),0,au));tl.store(Y+r,v)

@tr.jit
def inverse_cell(c,DT:tl.constexpr):
    if DT == tl.bfloat16:
        return au(mu(tl.abs(c),0.0078125),1.1754943508222875e-38)
    else:
        return au(mu(tl.abs(c),0.0009765625),2.98023223876953125e-8)

@tr.jit
def initial(C,QN,WN,R,A,HN,ZL,ZH,L,U,Bad,N:tl.constexpr,NG:tl.constexpr,G:tl.constexpr,ACC:tl.constexpr,B:tl.constexpr,DIRECT:tl.constexpr):
    t=tl.program_id(1); i=tl.program_id(0)*B+tl.arange(0,B); g=tl.arange(0,G); p=t*N+i
    c=tl.load(C+p,i<N,0).to(tl.float32);qn=tl.load(QN+i,i<N,0);wn=tl.load(WN+i,i<N,0)
    hn=tl.load(HN+t);a=tl.load(A+t*NG+g,g<NG,0)
    r=tl.load(R+i[:,None]*NG+g[None,:],(i[:,None]<N)&(g[None,:]<NG),0)
    # FP16 RN output inverse-cell radius <= |c|*2^-10 + 2^-25.
    e=au(mu(mu(hn,qn),ACC),inverse_cell(c,C.dtype.element_ty))
    if DIRECT:
        zl=tl.load(ZL+p,i<N,0);zh=tl.load(ZH+p,i<N,0)
    else:
        zl=ad(c,-e);zh=au(c,e)
    rad=tl.reduce(mu(r,a[None,:]),1,au);stock=mu(mu(hn,wn),ACC);total=au(rad,stock)
    DT:tl.constexpr=tl.bfloat16 if C.dtype.element_ty==tl.bfloat16 else tl.float16
    lo=ad(zl,-total).to(DT,fp_downcast_rounding="rtne").to(tl.float32);hi=au(zh,total).to(DT,fp_downcast_rounding="rtne").to(tl.float32)
    ok=finite(zl)&finite(zh)&finite(lo)&finite(hi)&(lo<=hi)
    if tl.sum(((i<N)&~ok).to(tl.int32),0)>0:tl.atomic_or(Bad,1,sem='relaxed')
    tl.store(ZL+p,zl,i<N);tl.store(ZH+p,zh,i<N);tl.store(L+p,lo,i<N);tl.store(U+p,hi,i<N)

@tr.jit
def native_rows(H,W,WN,HN,Ids,Count,Mask,Values,Lower,Upper,Bad,N:tl.constexpr,D:tl.constexpr,R:tl.constexpr,ACC:tl.constexpr,B:tl.constexpr,SEED:tl.constexpr,CHECK:tl.constexpr,ROW_BAD:tl.constexpr=False,Rows=None,GROUP:tl.constexpr=-1,ActualM=None):
    # Seed: per-token IDs, no partial GEMM assumptions. Final: union IDs;
    # verify only retained logits, not padded or another token's candidates.
    i=tl.program_id(0);t=tl.program_id(1);j=tl.arange(0,B)
    if SEED:
        active=True;r=tl.load(Ids+t*R+i).to(tl.int64)
    else:
        c=tl.load(Count);active=(i<c)&(c>=0)&(c<=R);r=tl.load(Ids+i,active,0).to(tl.int64)
    if ActualM is not None:active=active&(t<tl.load(ActualM))
    if GROUP>=0:
        active=active&(tl.load(Rows+t)==GROUP)
    good=(r>=0)&(r<N)
    if active&~good:tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
    if not SEED:
        active=active&good&tl.load(Mask+t*N+r,active&good,0).to(tl.int1)
    if active&good:
        h=tl.load(H+t*D+j,j<D,0).to(tl.float32);w=tl.load(W+r*D+j,j<D,0).to(tl.float32)
        dl=tl.reduce(md(h,w),0,ad);du=tl.reduce(mu(h,w),0,au)
        e=mu(mu(tl.load(HN+t),tl.load(WN+r)),ACC)
        lo=ad(dl,-e).to(H.dtype.element_ty,fp_downcast_rounding="rtne");hi=au(du,e).to(H.dtype.element_ty,fp_downcast_rounding="rtne")
        l=lo.to(tl.float32);u=hi.to(tl.float32)
        if ~(finite(l)&finite(u)&(l<=u)):tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
        if SEED:
            tl.store(Lower+t*R+i,l);tl.store(Upper+t*R+i,u)
        if CHECK:
            v=tl.load(Values+t*R+i).to(H.dtype.element_ty)
            # Signed zero not guaranteed by real interval arithmetic.
            lb=lo.to(tl.int16,bitcast=True);ub=hi.to(tl.int16,bitcast=True);vb=v.to(tl.int16,bitcast=True)
            if (lb!=ub)|(lb!=vb)|(l==0):tl.atomic_or(Bad+(t if ROW_BAD else 0),2,sem='relaxed')
    elif SEED:
        tl.store(Lower+t*R+i,-float('inf'));tl.store(Upper+t*R+i,float('inf'))

@tr.jit
def refine(H,A,HN,Ids,Count,P,S,R,WN,ZL,ZH,L,U,T,Bad,N:tl.constexpr,D:tl.constexpr,QG:tl.constexpr,NG:tl.constexpr,BITS:tl.constexpr,ACC:tl.constexpr,B:tl.constexpr,G:tl.constexpr,CTA:tl.constexpr):
    t=tl.program_id(1);p0=tl.program_id(0);j=tl.arange(0,B);g=tl.arange(0,G)
    raw=tl.load(Count+t)
    if (raw<0)|(raw>N):tl.atomic_or(Bad,1,sem='relaxed')
    count=tl.maximum(0,tl.minimum(raw,N))
    h=tl.load(H+t*D+j,j<D,0).to(tl.float32);a=tl.load(A+t*NG+g,g<NG,0);hn=tl.load(HN+t)
    # One residual stage per launch: bounded loop; no nested dynamic fusion.
    for p in range(p0,count,CTA):
        r=tl.load(Ids+t*N+p).to(tl.int64)
        if (r>=0)&(r<N):
            idx=t*N+r
            byte=tl.load(P+r*(D*BITS//8)+j//(8//BITS),j<D,0).to(tl.int32)
            code=(byte>>((j%(8//BITS))*BITS))&((1<<BITS)-1)
            sc=tl.load(S+r*(D//QG)+j//QG,j<D,0).to(tl.float32)
            v=(2*code-((1<<BITS)-1)).to(tl.float32)*sc # exact for FP16 scale and <= 3
            dl=tl.reduce(md(h,v),0,ad);du=tl.reduce(mu(h,v),0,au)
            zl=ad(tl.load(ZL+idx),dl);zh=au(tl.load(ZH+idx),du)
            rr=tl.load(R+r*NG+g,g<NG,0);rad=tl.reduce(mu(a,rr),0,au)
            total=au(rad,mu(mu(hn,tl.load(WN+r)),ACC))
            lo=ad(zl,-total).to(H.dtype.element_ty,fp_downcast_rounding="rtne").to(tl.float32);hi=au(zh,total).to(H.dtype.element_ty,fp_downcast_rounding="rtne").to(tl.float32)
            l=tl.maximum(tl.load(L+idx).to(tl.float32),lo);u=tl.minimum(tl.load(U+idx).to(tl.float32),hi)
            ok=finite(zl)&finite(zh)&finite(lo)&finite(hi)&(l<=u)
            if ~ok:tl.atomic_or(Bad,1,sem='relaxed')
            tl.store(ZL+idx,zl);tl.store(ZH+idx,zh);tl.store(L+idx,l);tl.store(U+idx,u)
        else:tl.atomic_or(Bad,1,sem='relaxed')

@tr.jit
def compact(U,SM,T,Ids,Count,Bad,N:tl.constexpr,B:tl.constexpr):
    t=tl.program_id(1);i=tl.program_id(0)*B+tl.arange(0,B);u=tl.load(U+t*N+i,i<N,0).to(tl.float32);s=tl.load(SM+t*N+i,i<N,1)
    mask=(i<N)&~s&((u>=tl.load(T+t))|~finite(u));v=mask.to(tl.int32);k=tl.sum(v,0);pos=tl.cumsum(v,0)-1
    if k>0:
        base=tl.atomic_add(Count+t,k,sem='relaxed');dst=base+pos
        if (base<0)|(base+k>N):tl.atomic_or(Bad,1,sem='relaxed')
        tl.store(Ids+t*N+dst,i,mask&(dst>=0)&(dst<N))

@tr.jit
def coarse_direct(H,Q,ZL,ZH,N:tl.constexpr,D:tl.constexpr,B:tl.constexpr):
    r=tl.program_id(0).to(tl.int64);t=tl.program_id(1);j=tl.arange(0,B)
    h=tl.load(H+t*D+j,j<D,0).to(tl.float32);q=tl.load(Q+r*D+j,j<D,0)
    tl.store(ZL+t*N+r,tl.reduce(md(h,q),0,ad));tl.store(ZH+t*N+r,tl.reduce(mu(h,q),0,au))
