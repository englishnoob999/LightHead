"""One packed low-digit correction with directed bounds."""
import triton as tr
import triton.language as tl
from lighthead.bounds.directed.kernels import au, ad, mu, md, finite

@tr.jit
def refine_split_int8(H,A,HN,Ids,Count,P,S,R,WN,ZL,ZH,L,U,T,NextIds,NextCount,Bad,N:tl.constexpr,D:tl.constexpr,QG:tl.constexpr,NG:tl.constexpr,BITS:tl.constexpr,ACC:tl.constexpr,B:tl.constexpr,G:tl.constexpr,CTA:tl.constexpr,ROW_BAD:tl.constexpr=False):
    t=tl.program_id(1);p0=tl.program_id(0);j=tl.arange(0,B);g=tl.arange(0,G)
    raw=tl.load(Count+t)
    if (raw<0)|(raw>N):tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
    count=tl.maximum(0,tl.minimum(raw,N))
    h=tl.load(H+t*D+j,j<D,0).to(tl.float32);a=tl.load(A+t*NG+g,g<NG,0);hn=tl.load(HN+t)
    # One residual stage per launch: bounded loop; no nested dynamic fusion.
    for p in range(p0,count,CTA):
        r=tl.load(Ids+t*N+p).to(tl.int64)
        if (r>=0)&(r<N):
            idx=t*N+r
            # Contiguous little-endian bitstream, including codes crossing bytes.
            bit=j*BITS
            off=bit//8
            stride=D*BITS//8
            b0=tl.load(P+r*stride+off,j<D,0).to(tl.int32)
            b1=tl.load(P+r*stride+off+1,(j<D)&(off+1<stride),0).to(tl.int32)
            code=((b0|(b1<<8))>>(bit%8))&((1<<BITS)-1)
            # S stores the original FP16 high scale. Divide by the power
            # of two in FP32, then multiply by the centered low digit.
            sc=tl.load(S+r*(D//QG)+j//QG,j<D,0).to(tl.float32)
            v=(code-(1<<(BITS-1))).to(tl.float32)*sc*(1.0/(1<<BITS))
            # A product h*v need not be exact: directed multiply both ways.
            dl=tl.reduce(md(h,v),0,ad);du=tl.reduce(mu(h,v),0,au)
            zl=ad(tl.load(ZL+idx),dl);zh=au(tl.load(ZH+idx),du)
            rr=tl.load(R+r*NG+g,g<NG,0);rad=tl.reduce(mu(a,rr),0,au)
            total=au(rad,mu(mu(hn,tl.load(WN+r)),ACC))
            lo=ad(zl,-total).to(H.dtype.element_ty,fp_downcast_rounding="rtne").to(tl.float32);hi=au(zh,total).to(H.dtype.element_ty,fp_downcast_rounding="rtne").to(tl.float32)
            l=tl.maximum(tl.load(L+idx),lo);u=tl.minimum(tl.load(U+idx),hi)
            ok=finite(zl)&finite(zh)&finite(lo)&finite(hi)&(l<=u)
            if ~ok:tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
            tl.store(ZL+idx,zl);tl.store(ZH+idx,zh);tl.store(L+idx,l);tl.store(U+idx,u)
            # Intersected upper endpoint is nonincreasing. Only survivors
            # can enter the next plane. Out-of-range counts/IDs fail closed.
            if (u>=tl.load(T+t))|~ok:
                dst=tl.atomic_add(NextCount+t,1,sem='relaxed')
                if (dst>=0)&(dst<N):tl.store(NextIds+t*N+dst,r.to(tl.int32))
                else:tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
        else:tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')

