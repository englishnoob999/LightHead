"""Two-stage initial residual bound, with directed FP32 rounding.

R and A contain nonnegative, already outward residual/hidden group norms.
Their Euclidean norms are themselves computed with directed operations.
Cauchy-Schwarz plus an exact host rounding allowance encloses even the
upward-rounded original group dot. Only a finite, strictly below-cutoff
nonseed can skip that original dot. All live intervals use the precise
group dot; dense audits and large-K re-emission use it for every lane.
"""
import triton as tr
import triton.language as tl
from lighthead.bounds.directed.kernels import au,ad,mu,finite


@tr.jit
def _endpoints(zl,zh,rad,stock,DT:tl.constexpr):
    total=au(rad,stock)
    lo=ad(zl,-total).to(DT,fp_downcast_rounding="rtne").to(tl.float32)
    hi=au(zh,total).to(DT,fp_downcast_rounding="rtne").to(tl.float32)
    ok=finite(zl)&finite(zh)&finite(lo)&finite(hi)&(lo<=hi)
    return lo,hi,ok


@tr.jit
def initial_endpoints(R,a,t,i,g,zl,zh,stock,seed,threshold,
                      N:tl.constexpr,NG:tl.constexpr,DT:tl.constexpr,
                      RNorm=None,ANorm=None,FACTOR:tl.constexpr=1.,
                      SLACK:tl.constexpr=0.,FullStore=None,CheapCount=None):
    if RNorm is not None and ANorm is not None:
        rn=tl.load(RNorm+i,i<N,0.)
        an=tl.load(ANorm+t)
        # Inflated bound on the original directed group dot (not just
        # an FP64 ideal real dot), including underflow absolute error.
        fast=au(mu(mu(rn,an),FACTOR),SLACK)
        lo,hi,ok=_endpoints(zl,zh,fast,stock,DT)
        safe=ok&finite(rn)&finite(an)&finite(fast)&finite(stock)&(rn>=0.)&(an>=0.)&(stock>=0.)&(zl<=zh)
        skip=(i<N)&~seed&safe&finite(threshold)&(hi<threshold)
        if FullStore is not None:
            skip=skip&~tl.load(FullStore)
        if CheapCount is not None:
            ct=tl.sum(skip.to(tl.int32),0)
            if ct>0:tl.atomic_add(CheapCount+t,ct,sem='relaxed')
        need=(i<N)&~skip
        # Whole dead tiles do not load R or perform any group reduction.
        # Live tiles keep their original reduction shape and rounding;
        # masked lanes are independent of the surviving rows.
        if tl.sum(need.to(tl.int32),0)>0:
            r=tl.load(R+i[:,None]*NG+g[None,:],need[:,None]&(g[None,:]<NG),0.)
            precise=tl.reduce(mu(r,a[None,:]),1,au)
            l,u,v=_endpoints(zl,zh,precise,stock,DT)
            lo=tl.where(need,l,lo);hi=tl.where(need,u,hi);ok=tl.where(need,v,ok)
    else:
        r=tl.load(R+i[:,None]*NG+g[None,:],(i[:,None]<N)&(g[None,:]<NG),0.)
        rad=tl.reduce(mu(r,a[None,:]),1,au)
        lo,hi,ok=_endpoints(zl,zh,rad,stock,DT)
    return lo,hi,ok
