"""Tensor Core initial screening on outward-quantized nonnegative norms.

Only certificate metadata is quantized. R and A are nonnegative FP32 group
norm bounds. For each row choose a positive binary power-of-two scale s,
then q=ceil_up(x/s) in [0,127], so x <= s*q. INT8 dot accumulates in exact
INT32 (padded K <=1024 implies sum < 2**24). Directed FP32 rescaling, plus
an outward rounding allowance for the original FP32 RP group reduction,
encloses the former residual radius. Coarse/model logits, seed threshold,
residual refinement and final LM-head rescore are unchanged.
"""
import torch
import triton as tr
import triton.language as tl
from lighthead.bounds.directed.kernels import au,ad,mu,finite,inverse_cell
from lighthead.bounds.directed.mathbound import upward_dot_allowance


@tr.jit
def _quantize(X,Q,Scale,G:tl.constexpr,K:tl.constexpr):
    row=tl.program_id(0)
    j=tl.arange(0,K)
    x=tl.load(X+row*G+j,j<G,0.).to(tl.float32)
    bits=x.to(tl.int32,bitcast=True)
    magnitude=bits&0x7fffffff
    valid=(magnitude<0x7f800000)&((bits>=0)|(magnitude==0))
    positive=valid&(magnitude!=0)
    maximum=tl.max(tl.where(valid,x,0.),0)
    # Power-of-two scaling obtained from the binary32 exponent. The
    # reciprocal is also normal; no approximate reciprocal/log2 used.
    exp=(maximum.to(tl.int32,bitcast=True)>>23)&255
    e=tl.maximum(exp-6,1)
    scale=(e<<23).to(tl.float32,bitcast=True)
    e+= (maximum>mu(scale,127.)).to(tl.int32)
    scale=(e<<23).to(tl.float32,bitcast=True)
    inv=((254-e)<<23).to(tl.float32,bitcast=True)
    scale=tl.where(maximum==0.,1.,scale)
    inv=tl.where(maximum==0.,1.,inv)
    # Explicit upward product; positive subnormal values still use at
    # least one integer unit. q*scale is exact for finite normal results.
    q=tl.ceil(mu(tl.where(valid,x,0.),inv))
    q=tl.where(positive,tl.maximum(q,1.),0.)
    ok=tl.sum((~valid|(q<0.)|(q>127.)|~finite(q)|(mu(q,scale)<x)).to(tl.int32),0)==0
    tl.store(Q+row*K+j,tl.where(ok,q,0.).to(tl.int8))
    tl.store(Scale+row,tl.where(ok,scale,-1.))


def quantize_norms(x):
    if x.ndim!=2 or x.dtype!=torch.float32 or not x.is_contiguous():
        raise ValueError('contiguous FP32 group norms required')
    m,g=x.shape
    k=max(32,tr.next_power_of_2(g))
    if k>1024:raise ValueError('integer norm dot exceeds exact FP32 conversion range')
    q=torch.empty((m,k),device=x.device,dtype=torch.int8)
    s=torch.empty((m,),device=x.device,dtype=torch.float32)
    _quantize[(m,)](x,q,s,g,k,num_warps=1 if k<=32 else 4,enable_fp_fusion=False)
    return q,s


@tr.jit
def int8_initial_emit(C,QN,WN,HN,AQ,AS,RQ,RS,ZL,ZH,L,U,SM,T,Ids,Count,Bad,Mask,
                      M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,ACC:tl.constexpr,
                      FACTOR:tl.constexpr,SLACK:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,
                      ROW_BAD:tl.constexpr,STORE_CENTER:tl.constexpr=True,
                      ActualM=None,PAD_LO:tl.constexpr=False):
    rows=tl.program_id(0)*BM+tl.arange(0,BM)
    cols=tl.program_id(1)*BN+tl.arange(0,BN)
    g=tl.arange(0,K)
    real=M if ActualM is None else tl.load(ActualM)
    active=(rows<M)&(rows<real)
    valid=active[:,None]&(cols[None,:]<N)
    ai=tl.load(AQ+rows[:,None]*K+g[None,:],active[:,None],0)
    ri=tl.load(RQ+cols[:,None]*K+g[None,:],cols[:,None]<N,0)
    sa=tl.load(AS+rows,active,0.)
    sr=tl.load(RS+cols,cols<N,0.)
    # Signed int8, nonnegative codes. 127*127*1024 < 2**24, so
    # the integer accumulation and its conversion to FP32 are exact.
    dot=tl.dot(ai,tl.trans(ri),out_dtype=tl.int32)
    rad=au(mu(mu(mu(dot.to(tl.float32),sa[:,None]),sr[None,:]),FACTOR),SLACK)
    p=rows[:,None]*N+cols[None,:]
    c=tl.load(C+p,valid,0.).to(tl.float32)
    qn=tl.load(QN+cols,cols<N,0.)
    wn=tl.load(WN+cols,cols<N,0.)
    hn=tl.load(HN+rows,active,0.)
    e=au(mu(mu(hn[:,None],qn[None,:]),ACC),inverse_cell(c,C.dtype.element_ty))
    zl=ad(c,-e);zh=au(c,e)
    total=au(rad,mu(mu(hn[:,None],wn[None,:]),ACC))
    DT:tl.constexpr=tl.bfloat16 if C.dtype.element_ty==tl.bfloat16 else tl.float16
    lo=ad(zl,-total).to(DT,fp_downcast_rounding="rtne").to(tl.float32)
    hi=au(zh,total).to(DT,fp_downcast_rounding="rtne").to(tl.float32)
    ok=finite(zl)&finite(zh)&finite(lo)&finite(hi)&(lo<=hi)&(sa[:,None]>0.)&(sr[None,:]>0.)&(dot>=0)
    seed=tl.load(SM+p,valid,True).to(tl.int1)
    threshold=tl.load(T+rows,active,float('inf'))
    # A failed row is explicitly marked below. Do not send its invalid
    # intervals through all refinement planes before Stock fallback.
    keep=valid&~seed&ok&(hi>=threshold[:,None])
    # Same seed-only mask and sparse store semantics as initial_emit.
    tl.store(Mask+p,seed,valid)
    live=valid&(keep|seed)
    if STORE_CENTER:
        tl.store(ZL+p,zl,live);tl.store(ZH+p,zh,live)
    tl.store(L+p,lo,live);tl.store(U+p,hi,live)
    if PAD_LO:
        tl.store(L+p,0.,(rows[:,None]<M)&~active[:,None]&(cols[None,:]<N))
    v=keep.to(tl.int32)
    count=tl.sum(v,1)
    pos=tl.cumsum(v,1)-1
    base=tl.atomic_add(Count+rows,count,mask=active&(count>0),sem='relaxed')
    base=tl.where(count>0,base,0)
    dst=base[:,None]+pos
    tl.store(Ids+rows[:,None]*N+dst,cols[None,:],keep&(dst>=0)&(dst<N))
    invalid=(tl.sum((valid&~ok).to(tl.int32),1)>0)|((count>0)&((base<0)|(base+count>N)))
    if ROW_BAD:
        tl.atomic_or(Bad+rows,1,mask=active&invalid,sem='relaxed')
    else:
        if tl.sum((active&invalid).to(tl.int32),0)>0:tl.atomic_or(Bad,1,sem='relaxed')


def emit_norm_int8(y,qn,wn,hn,an,rq,rs,zl,zh,lo,hi,sm,t,src,ct,bad,mask,acc,
                   *,rowwise,store_center=True,actual_m=None,pad_lo=False):
    aq,sa=quantize_norms(an)
    m,n=y.shape;k=aq.shape[1]
    factor,slack=upward_dot_allowance(tr.next_power_of_2(an.shape[1]))
    int8_initial_emit[(tr.cdiv(m,16),tr.cdiv(n,64))](
        y,qn,wn,hn,aq,sa,rq,rs,zl,zh,lo,hi,sm,t,src,ct,bad,mask,
        m,n,k,acc,factor,slack,16,64,rowwise,store_center,actual_m,pad_lo,
        num_warps=4,enable_fp_fusion=False)
