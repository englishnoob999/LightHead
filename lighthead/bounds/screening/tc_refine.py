"""Opt-in batched, certified first residual prefilter (FP16 activations).

Work in 16-query tiles. Compact their initial candidate union, unpack the
first sign plane in registers, and evaluate two signed INT8 matrix products
per quantization group. No expanded residual weight allocation. The two
digits represent a rounded 14-bit activation with a measured outward L1
error, not a heuristic approximation to the original logits.

Only candidates proved below the existing seed cutoff are removed. All
others retain their original endpoints and use the original fused residual
kernel, including all three residual planes. Overflow/unsupported shapes
do not lose candidates. The original Native rescore/sampler is unchanged.
"""
import torch
import triton as tr
import triton.language as tl
from lighthead.bounds.directed.kernels import au,ad,mu,finite
from lighthead.bounds.directed.mathbound import upward_dot_allowance
from .norm_int8 import quantize_norms

ROWS=16
DEFAULT_CAP=32768


@tr.jit
def _activation_digits(H,Hi,Lo,Scale,Error,D:tl.constexpr,QG:tl.constexpr):
    row=tl.program_id(0);group=tl.program_id(1)
    j=tl.arange(0,QG)
    p=row*D+group*QG+j
    x=tl.load(H+p).to(tl.float32)
    valid=finite(x)
    z=tl.where(valid,x,0.)
    a=tl.max(tl.abs(z),0)
    exp=(a.to(tl.int32,bitcast=True)>>23)&255
    e=tl.maximum(exp-13,1)
    s=(e<<23).to(tl.float32,bitcast=True)
    e+=(a>mu(s,16256.)).to(tl.int32)
    s=(e<<23).to(tl.float32,bitcast=True)
    inv=((254-e)<<23).to(tl.float32,bitcast=True)
    # FP16 domain, power-of-two scale, and bounded integer code. The
    # rounding rule used to select q is immaterial: bound the actual error.
    q=tl.maximum(-16256.,tl.minimum(16256.,tl.floor(z*inv+0.5))).to(tl.int32)
    hi=(q+64)>>7
    lo=q-(hi<<7)
    approx=q.to(tl.float32)*s
    err=tl.reduce(tl.maximum(au(z,-approx),au(approx,-z)),0,au)
    ok=(tl.sum((~valid).to(tl.int32),0)==0)&finite(err)&(err>=0.)
    tl.store(Hi+p,hi.to(tl.int8));tl.store(Lo+p,lo.to(tl.int8))
    tl.store(Scale+row*(D//QG)+group,tl.where(ok,s,-1.))
    tl.store(Error+row*(D//QG)+group,tl.where(ok,err,float('inf')))


@tr.jit
def _membership(Ids,Count,Members,Bad,N:tl.constexpr,M:tl.constexpr,BM:tl.constexpr,
                B:tl.constexpr,CTA:tl.constexpr,ROW_BAD:tl.constexpr,ActualM=None):
    row=tl.program_id(1);p=tl.program_id(0)
    active=True if ActualM is None else row<tl.load(ActualM)
    if active:
        raw=tl.load(Count+row)
        if (raw<0)|(raw>N):
            tl.atomic_or(Bad+(row if ROW_BAD else 0),1,sem='relaxed')
        c=tl.maximum(0,tl.minimum(raw,N))
        bit=1<<(row%BM)
        j=tl.arange(0,B)
        for st in range(p*B,c,CTA*B):
            live=st+j<c
            k=tl.load(Ids+row*N+st+j,live,-1)
            ok=live&(k>=0)&(k<N)
            old=tl.atomic_or(Members+(row//BM)*N+k,bit,mask=ok,sem='relaxed')
            # Same token may occur in different queries, never twice in one.
            if tl.sum((live&(~ok|((old&bit)!=0))).to(tl.int32),0)>0:
                tl.atomic_or(Bad+(row if ROW_BAD else 0),1,sem='relaxed')


@tr.jit
def _union(Members,Ids,Count,N:tl.constexpr,CAP:tl.constexpr,B:tl.constexpr):
    group=tl.program_id(1)
    j=tl.program_id(0)*B+tl.arange(0,B)
    bits=tl.load(Members+group*N+j,j<N,0)
    keep=(j<N)&(bits!=0)
    v=keep.to(tl.int32)
    c=tl.sum(v,0);pos=tl.cumsum(v,0)-1
    if c>0:
        base=tl.atomic_add(Count+group,c,sem='relaxed')
        slot=base+pos
        tl.store(Ids+group*CAP+slot,j,keep&(slot<CAP))


@tr.jit
def _prune(Members,Union,UnionCount,QHi,QLo,AS,AE,P,S,AQ,AN,RQ,RS,HN,WN,ZH,L,U,T,
           M:tl.constexpr,N:tl.constexpr,D:tl.constexpr,QG:tl.constexpr,K:tl.constexpr,
           CAP:tl.constexpr,ACC:tl.constexpr,FACTOR:tl.constexpr,SLACK:tl.constexpr,
           BM:tl.constexpr,BN:tl.constexpr,ActualM=None):
    group=tl.program_id(1);block=tl.program_id(0)
    count=tl.load(UnionCount+group)
    # All-or-nothing per tile on overflow; leave its entire original list.
    if (count>block*BN)&(count<=CAP):
        ri=tl.arange(0,BM);r=group*BM+ri
        cj=block*BN+tl.arange(0,BN)
        real=M if ActualM is None else tl.load(ActualM)
        active=(r<M)&(r<real)
        c=tl.load(Union+group*CAP+cj,cj<count,0)
        valid=(cj<count)&(c>=0)&(c<N)
        member=tl.load(Members+group*N+c,valid,0)
        live=active[:,None]&valid[None,:]&((member[None,:]&(1<<ri[:,None]))!=0)
        up=tl.full((BM,BN),0.,tl.float32)
        ok=live
        j=tl.arange(0,QG)
        # Signed integer dot products and their combined result are exact:
        # abs(dot) <= 16256*QG < 2**24 for QG<=512. Scales are positive.
        for g in range(D//QG):
            hx=tl.load(QHi+r[:,None]*D+g*QG+j[None,:],active[:,None],0)
            lx=tl.load(QLo+r[:,None]*D+g*QG+j[None,:],active[:,None],0)
            b=tl.load(P+c[:,None]*(D//8)+g*(QG//8)+j[None,:]//8,valid[:,None],0).to(tl.int32)
            sign=tl.where(((b>>(j[None,:]%8))&1)!=0,1,-1).to(tl.int8)
            dh=tl.dot(hx,tl.trans(sign),out_dtype=tl.int32)
            dl=tl.dot(lx,tl.trans(sign),out_dtype=tl.int32)
            z=((dh<<7)+dl).to(tl.float32)
            xs=tl.load(AS+r*(D//QG)+g,active,0.)
            xe=tl.load(AE+r*(D//QG)+g,active,0.)
            ws=tl.load(S+c*(D//QG)+g,valid,0.).to(tl.float32)
            # Sum of sign*x <= scale_x*integer_dot + measured L1 error.
            # Multiply by nonnegative residual scale with directed rounding.
            v=mu(au(mu(z,xs[:,None]),xe[:,None]),ws[None,:])
            up=au(up,v)
            ok=ok&(xs[:,None]>0.)&(xe[:,None]>=0.)&finite(xe[:,None])&(ws[None,:]>=0.)&finite(ws[None,:])&finite(up)
        # Same residual norm certificate as the existing first plane, with
        # outward INT8 metadata rounding (not a point estimate).
        k=tl.arange(0,K)
        ai=tl.load(AQ+r[:,None]*K+k[None,:],active[:,None],0)
        rq=tl.load(RQ+c[:,None]*K+k[None,:],valid[:,None],0)
        sa=tl.load(AN+r,active,0.)
        sr=tl.load(RS+c,valid,0.)
        dot=tl.dot(ai,tl.trans(rq),out_dtype=tl.int32)
        rad=au(mu(mu(mu(dot.to(tl.float32),sa[:,None]),sr[None,:]),FACTOR),SLACK)
        hn=tl.load(HN+r,active,0.)
        wn=tl.load(WN+c,valid,0.)
        stock=mu(mu(hn[:,None],wn[None,:]),ACC)
        p=r[:,None]*N+c[None,:]
        zh=tl.load(ZH+p,live,0.)
        lo=tl.load(L+p,live,0.).to(tl.float32)
        old=tl.load(U+p,live,0.).to(tl.float32)
        th=tl.load(T+r,active,0.)
        upper=au(au(zh,up),au(rad,stock)).to(tl.float16,fp_downcast_rounding='rtne').to(tl.float32)
        ok=ok&(sa[:,None]>0.)&(sr[None,:]>0.)&(dot>=0)&(hn[:,None]>=0.)&(wn[None,:]>=0.)&finite(upper)&finite(lo)&finite(old)&finite(th[:,None])
        # Strict inequality: cutoff ties are never excluded. An inconsistent
        # bound also cannot remove anything. Non-pruned endpoints are untouched.
        drop=ok&(upper>=lo)&(upper<old)&(upper<th[:,None])
        tl.store(U+p,upper,drop)


@tr.jit
def _filter(Ids,Count,Out,OutCount,L,U,T,Bad,N:tl.constexpr,B:tl.constexpr,CTA:tl.constexpr,
            ROW_BAD:tl.constexpr,ActualM=None):
    row=tl.program_id(1);p=tl.program_id(0)
    active=True if ActualM is None else row<tl.load(ActualM)
    if active:
        count=tl.maximum(0,tl.minimum(tl.load(Count+row),N))
        th=tl.load(T+row);j=tl.arange(0,B)
        for start in range(p*B,count,CTA*B):
            live=start+j<count
            key=tl.load(Ids+row*N+start+j,live,-1)
            valid=live&(key>=0)&(key<N)
            lo=tl.load(L+row*N+key,valid,0.).to(tl.float32)
            hi=tl.load(U+row*N+key,valid,0.).to(tl.float32)
            good=valid&finite(lo)&finite(hi)&finite(th)&(lo<=hi)
            if tl.sum((live&~good).to(tl.int32),0)>0:
                tl.atomic_or(Bad+(row if ROW_BAD else 0),1,sem='relaxed')
            keep=valid&((hi>=th)|~good)
            v=keep.to(tl.int32);c=tl.sum(v,0);pos=tl.cumsum(v,0)-1
            if c>0:
                base=tl.atomic_add(OutCount+row,c,sem='relaxed')
                slot=base+pos
                tl.store(Out+row*N+slot,key,keep&(slot<N))
                if (base<0)|(base+c>N):
                    tl.atomic_or(Bad+(row if ROW_BAD else 0),1,sem='relaxed')


def prefilter(h,an,hn,wn,zh,lo,hi,t,src,ct,dst,nc,bad,packed,scale,rnorm_meta,acc,
              *,qg,rowwise=False,actual_m=None,capacity=DEFAULT_CAP):
    """Inverse-free certificate; returns union counts for diagnostics only."""
    m,d=h.shape;n=lo.shape[1];groups=tr.cdiv(m,ROWS);dev=h.device
    if h.dtype!=torch.float16 or qg not in (32,64,128,256,512) or d%qg or capacity<1:
        raise ValueError('unsupported integer residual prefilter geometry')
    cap=min(n,capacity)
    qhi=torch.empty_like(h,dtype=torch.int8);qlo=torch.empty_like(qhi)
    xs=torch.empty((m,d//qg),device=dev,dtype=torch.float32);xe=torch.empty_like(xs)
    _activation_digits[(m,d//qg)](h,qhi,qlo,xs,xe,d,qg,num_warps=4,enable_fp_fusion=False)
    aq,sa=quantize_norms(an);rq,sr=rnorm_meta;k=aq.shape[1]
    factor,slack=upward_dot_allowance(tr.next_power_of_2(an.shape[1]))
    members=torch.zeros((groups,n),device=dev,dtype=torch.int32)
    union=torch.empty((groups,cap),device=dev,dtype=torch.int32)
    count=torch.zeros(groups,device=dev,dtype=torch.int32)
    cta=16
    _membership[(cta,m)](src,ct,members,bad,n,m,ROWS,128,cta,rowwise,actual_m,num_warps=4)
    _union[(tr.cdiv(n,256),groups)](members,union,count,n,cap,256,num_warps=4)
    _prune[(tr.cdiv(cap,32),groups)](members,union,count,qhi,qlo,xs,xe,packed,scale,
        aq,sa,rq,sr,hn,wn,zh,lo,hi,t,m,n,d,qg,k,cap,acc,factor,slack,ROWS,32,actual_m,
        num_warps=4,enable_fp_fusion=False)
    nc.zero_()
    _filter[(cta,m)](src,ct,dst,nc,lo,hi,t,bad,n,128,cta,rowwise,actual_m,num_warps=4)
    return count
