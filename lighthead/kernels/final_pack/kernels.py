"""M1-only list pipeline. Arithmetic bodies copied from directed bounds; only scheduling changes.
Every launch of a numerical kernel disables FP fusion. Distinct source/destination
lists prevent read/write races. One residual plane per launch, bounded loops.
"""
import triton as tr
import triton.language as tl
from lighthead.bounds.directed.kernels import au, ad, mu, md, finite

@tr.jit
def initial_emit(C,QN,WN,R,A,HN,ZL,ZH,L,U,SM,T,Ids,Count,Bad,N:tl.constexpr,NG:tl.constexpr,G:tl.constexpr,ACC:tl.constexpr,B:tl.constexpr,DIRECT:tl.constexpr):
    t=0; i=tl.program_id(0)*B+tl.arange(0,B); g=tl.arange(0,G); p=t*N+i
    c=tl.load(C+p,i<N,0).to(tl.float32);qn=tl.load(QN+i,i<N,0);wn=tl.load(WN+i,i<N,0)
    hn=tl.load(HN+t);a=tl.load(A+t*NG+g,g<NG,0)
    r=tl.load(R+i[:,None]*NG+g[None,:],(i[:,None]<N)&(g[None,:]<NG),0)
    # FP16 RN output inverse-cell radius <= |c|*2^-10 + 2^-25.
    e=au(mu(mu(hn,qn),ACC),au(mu(tl.abs(c),0.0009765625),2.98023223876953125e-8))
    if DIRECT:
        zl=tl.load(ZL+p,i<N,0);zh=tl.load(ZH+p,i<N,0)
    else:
        zl=ad(c,-e);zh=au(c,e)
    rad=tl.reduce(mu(r,a[None,:]),1,au);stock=mu(mu(hn,wn),ACC);total=au(rad,stock)
    lo=ad(zl,-total).to(tl.float16,fp_downcast_rounding="rtne").to(tl.float32);hi=au(zh,total).to(tl.float16,fp_downcast_rounding="rtne").to(tl.float32)
    ok=finite(zl)&finite(zh)&finite(lo)&finite(hi)&(lo<=hi)
    if tl.sum(((i<N)&~ok).to(tl.int32),0)>0:tl.atomic_or(Bad,1,sem='relaxed')
    tl.store(ZL+p,zl,i<N);tl.store(ZH+p,zh,i<N);tl.store(L+p,lo,i<N);tl.store(U+p,hi,i<N)

    # Strict initial interval is identical to directed bounds. Emit each nonseed row once.
    seed=tl.load(SM+i,i<N,1).to(tl.int1)
    keep=(i<N)&~seed&((hi>=tl.load(T))|~ok)
    v=keep.to(tl.int32);nk=tl.sum(v,0);pos=tl.cumsum(v,0)-1
    if nk>0:
        base=tl.atomic_add(Count,nk,sem='relaxed');dst=base+pos
        if (base<0)|(base+nk>N):tl.atomic_or(Bad,1,sem='relaxed')
        tl.store(Ids+dst,i,keep&(dst>=0)&(dst<N))

@tr.jit
def refine_emit(H,A,HN,Ids,Count,P,S,R,WN,ZL,ZH,L,U,T,NextIds,NextCount,Bad,N:tl.constexpr,D:tl.constexpr,QG:tl.constexpr,NG:tl.constexpr,BITS:tl.constexpr,ACC:tl.constexpr,B:tl.constexpr,G:tl.constexpr,CTA:tl.constexpr):
    t=0;p0=tl.program_id(0);j=tl.arange(0,B);g=tl.arange(0,G)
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
            lo=ad(zl,-total).to(tl.float16,fp_downcast_rounding="rtne").to(tl.float32);hi=au(zh,total).to(tl.float16,fp_downcast_rounding="rtne").to(tl.float32)
            l=tl.maximum(tl.load(L+idx),lo);u=tl.minimum(tl.load(U+idx),hi)
            ok=finite(zl)&finite(zh)&finite(lo)&finite(hi)&(l<=u)
            if ~ok:tl.atomic_or(Bad,1,sem='relaxed')
            tl.store(ZL+idx,zl);tl.store(ZH+idx,zh);tl.store(L+idx,l);tl.store(U+idx,u)
            # Intersected upper endpoint is nonincreasing. Only survivors
            # can enter the next plane. Out-of-range counts/IDs fail closed.
            if (u>=tl.load(T))|~ok:
                dst=tl.atomic_add(NextCount,1,sem='relaxed')
                if (dst>=0)&(dst<N):tl.store(NextIds+dst,r.to(tl.int32))
                else:tl.atomic_or(Bad,1,sem='relaxed')
        else:tl.atomic_or(Bad,1,sem='relaxed')

@tr.jit
def pack_final(Seed,Ids,Count,Mask,Out,Total,Bad,N:tl.constexpr,S:tl.constexpr,CAP:tl.constexpr,B:tl.constexpr):
    j=tl.program_id(0)*B+tl.arange(0,B)
    c=tl.load(Count);good=(c>=0)&(c<=N-S)
    total=tl.where(good,c+S,CAP+1)
    if tl.program_id(0)==0:
        tl.store(Total,total)
        if ~good:tl.atomic_or(Bad,1,sem='relaxed')
    active=(j<CAP)&(j<total)&good
    seed=tl.load(Seed+j,active&(j<S),0).to(tl.int32)
    rest=tl.load(Ids+j-S,active&(j>=S)&(j-S<c),0)
    r=tl.where(j<S,seed,rest)
    valid=(r>=0)&(r<N)
    keep=tl.load(Mask+r,active&valid,0).to(tl.int1)
    if tl.sum((active&(~valid|~keep)).to(tl.int32),0)>0:tl.atomic_or(Bad,1,sem='relaxed')
    tl.store(Out+j,tl.where(active&valid,r,0),j<CAP)
