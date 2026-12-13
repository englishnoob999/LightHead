"""Conditional finite-precision certificate. See PROOF.md for its assumptions.
No empirical logit/probability margins. Bounds use outward FP64 arithmetic.
"""
import triton as tr
import triton.language as tl
from triton.language.extra import libdevice
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax

@tr.jit
def pack_rows(Seed,SV,Ids,Count,FV,T,Keys,Vals,Bad,N:tl.constexpr,S:tl.constexpr,R:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    n=tl.load(Count); t=tl.load(T)
    a=i<S; b=(i>=S)&(i<S+R)&(i-S<n)&(n>=0)&(n<=R)
    si=tl.load(Seed+i,a,0).to(tl.int64); sv=tl.load(SV+i,a,0)
    fi=tl.load(Ids+i-S,b,0).to(tl.int64); fv=tl.load(FV+i-S,b,0)
    key=tl.where(a,si,fi); val=tl.where(a,sv,fv)
    valid=a|b
    fail=valid&((key<0)|(key>=N)|~(tl.abs(val.to(tl.float32))<float('inf')))
    if (tl.sum(fail.to(tl.int32),0)>0)|(n<0)|(n>R)|~(tl.abs(t)<float('inf')):
        tl.atomic_or(Bad,1,sem='relaxed')
    tl.store(Keys+i,tl.where(valid&~fail,key,N),i<S+R)
    tl.store(Vals+i,tl.where(valid&~fail,val,-float('inf')),i<S+R)

# PTX directed rounding for double endpoints. No FTZ on f64.
@tr.jit
def add_lo(a,b):
    return tl.inline_asm_elementwise('add.rm.f64 $0, $1, $2;', '=d,d,d',[a,b],dtype=tl.float64,is_pure=True,pack=1)
@tr.jit
def add_hi(a,b):
    return tl.inline_asm_elementwise('add.rp.f64 $0, $1, $2;', '=d,d,d',[a,b],dtype=tl.float64,is_pure=True,pack=1)
@tr.jit
def mul_lo(a,b):
    return tl.inline_asm_elementwise('mul.rm.f64 $0, $1, $2;', '=d,d,d',[a,b],dtype=tl.float64,is_pure=True,pack=1)
@tr.jit
def mul_hi(a,b):
    return tl.inline_asm_elementwise('mul.rp.f64 $0, $1, $2;', '=d,d,d',[a,b],dtype=tl.float64,is_pure=True,pack=1)
@tr.jit
def p_cut(s,kth,top,TARGET:tl.constexpr,B:tl.constexpr):
    i=tl.arange(0,B)
    active=(s>=kth)&(tl.abs(s)<float('inf'))
    m=tl.sum(active.to(tl.int32),0).to(tl.float64)
    # expf of the SAME FP32 subtraction as Torch.
    delta=tl.where(active,s-top,0.0)
    e=libdevice.exp(delta).to(tl.float64)
    u=tl.full((),2.0**-24,tl.float64);tiny=tl.full((),2.0**-126,tl.float64)
    zero=tl.full((),0.,tl.float64);one=tl.full((),1.,tl.float64)
    target=tl.full((),TARGET,tl.float64)
    eps=add_hi(mul_hi(e,16.*u),4.*tiny)
    wl=tl.where(active,tl.maximum(zero,add_lo(e,-eps)),zero)
    wh=tl.where(active,add_hi(e,eps),zero)
    pl=tl.associative_scan(wl,0,add_lo);ph=tl.associative_scan(wh,0,add_hi)
    sl=tl.sum(tl.where(i==B-1,pl,zero),0);sh=tl.sum(tl.where(i==B-1,ph,zero),0)
    # At most m nonzero summands per expression tree; gamma_m <= 2*m*u.
    g=2.*m*u;under=2.*m*tiny
    dl=add_lo(mul_lo(sl,one-g),-under);dh=add_hi(mul_hi(sh,one+g),under)
    # Cross-multiply positive denominators. This avoids FP64 division, and
    # proves the same prefix bounds with outward rounding at each operation.
    err_hi=add_hi(mul_hi(m*tiny,one+g),under)
    err_lo=add_hi(mul_hi(m*tiny,one-g),under)
    rm_rhs=mul_lo(dl,add_lo(target,-err_hi))
    kp_rhs=mul_hi(dh,add_hi(target,err_lo))
    rm_lhs=mul_hi(mul_hi(ph,one+8.*u),one+g)
    kp_lhs=mul_lo(mul_lo(pl,one-8.*u),one-g)
    remove=active&(rm_lhs<=rm_rhs)&(i!=B-1)
    keep=active&((kp_lhs>kp_rhs)|(i==B-1))
    unknown=active&~(remove|keep)
    rmax=tl.max(tl.where(remove,s,-float('inf')),0)
    kmin=tl.min(tl.where(keep,s,float('inf')),0)
    good=(dl>0.)&(tl.sum(unknown.to(tl.int32),0)==0)&(rmax<kmin)
    return kmin,good

@tr.jit
def p_cut_runtime(s,kth,top,TARGET,B:tl.constexpr):
    i=tl.arange(0,B)
    active=(s>=kth)&(tl.abs(s)<float('inf'))
    m=tl.sum(active.to(tl.int32),0).to(tl.float64)
    # expf of the SAME FP32 subtraction as Torch.
    delta=tl.where(active,s-top,0.0)
    e=libdevice.exp(delta).to(tl.float64)
    u=tl.full((),2.0**-24,tl.float64);tiny=tl.full((),2.0**-126,tl.float64)
    zero=tl.full((),0.,tl.float64);one=tl.full((),1.,tl.float64)
    target=tl.cast(TARGET,tl.float64)
    eps=add_hi(mul_hi(e,16.*u),4.*tiny)
    wl=tl.where(active,tl.maximum(zero,add_lo(e,-eps)),zero)
    wh=tl.where(active,add_hi(e,eps),zero)
    pl=tl.associative_scan(wl,0,add_lo);ph=tl.associative_scan(wh,0,add_hi)
    sl=tl.sum(tl.where(i==B-1,pl,zero),0);sh=tl.sum(tl.where(i==B-1,ph,zero),0)
    # At most m nonzero summands per expression tree; gamma_m <= 2*m*u.
    g=2.*m*u;under=2.*m*tiny
    dl=add_lo(mul_lo(sl,one-g),-under);dh=add_hi(mul_hi(sh,one+g),under)
    # Cross-multiply positive denominators. This avoids FP64 division, and
    # proves the same prefix bounds with outward rounding at each operation.
    err_hi=add_hi(mul_hi(m*tiny,one+g),under)
    err_lo=add_hi(mul_hi(m*tiny,one-g),under)
    rm_rhs=mul_lo(dl,add_lo(target,-err_hi))
    kp_rhs=mul_hi(dh,add_hi(target,err_lo))
    rm_lhs=mul_hi(mul_hi(ph,one+8.*u),one+g)
    kp_lhs=mul_lo(mul_lo(pl,one-8.*u),one-g)
    remove=active&(rm_lhs<=rm_rhs)&(i!=B-1)
    keep=active&((kp_lhs>kp_rhs)|(i==B-1))
    unknown=active&~(remove|keep)
    rmax=tl.max(tl.where(remove,s,-float('inf')),0)
    kmin=tl.min(tl.where(keep,s,float('inf')),0)
    good=(dl>0.)&(tl.sum(unknown.to(tl.int32),0)==0)&(rmax<kmin)
    return kmin,good

@tr.jit
def certify(V,Keys,HeadGood,Force,Threshold,Good,Reason,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,P:tl.constexpr,TARGET:tl.constexpr,B:tl.constexpr):
    i=tl.arange(0,B)
    head=tl.load(HeadGood)
    good=False;reason=3;threshold=0.0
    if head:
        x=tl.load(V+i,i<M,-float('inf')).to(tl.float32)
        keys=tl.load(Keys+i,i<M,N)
        valid=(i<M)&(keys>=0)&(keys<N)
        finite=tl.abs(x)<float('inf')
        # Duplicate valid token IDs would violate the head's set semantics.
        sorted_keys=tl.sort(tl.where(valid,keys,N),descending=False)
        prev=tl.gather(sorted_keys,tl.maximum(i-1,0),axis=0)
        duplicate=tl.sum(((i>0)&(sorted_keys<N)&(sorted_keys==prev)).to(tl.int32),0)>0
        n=tl.sum(valid.to(tl.int32),0)
        wellformed=(n>=K)&(~duplicate)&(tl.sum((valid&~finite).to(tl.int32),0)==0)
        reason=4 # malformed -> full stock
        if wellformed:
            s=tl.sort(tl.where(valid,x,-float('inf')),descending=False)
            top=tl.max(s,0); kth=tl.max(tl.where(i==B-K,s,-float('inf')),0)
            active=(s>=kth)&(tl.abs(s)<float('inf'))
            m=tl.sum(active.to(tl.int32),0).to(tl.float64)
            threshold=kth;good=True;reason=0
            if P<1.0:
                # Common case: one warp worth of actual top-k support, not
                # 1024 FP64 lanes. Larger tied supports still use the same proof.
                if B>32:
                    if m<=32.:
                        small=tl.gather(s,tl.arange(0,32)+B-32,axis=0)
                        threshold,good=p_cut(small,kth,top,TARGET,32)
                    else:
                        threshold,good=p_cut(s,kth,top,TARGET,B)
                else:
                    threshold,good=p_cut(s,kth,top,TARGET,B)
                reason=tl.where(good,0,1)
            if tl.load(Force):
                good=False;reason=1
    tl.store(Threshold,threshold);tl.store(Good,good);tl.store(Reason,reason)

@tr.jit
def sample_compact(V,Keys,Threshold,Good,Mapping,Seeds,Pos,Out,M:tl.constexpr,N:tl.constexpr,B:tl.constexpr,FP64:tl.constexpr):
    if tl.load(Good):
        i=tl.arange(0,B)
        keys=tl.load(Keys+i,i<M,N).to(tl.int64)
        # Ascending original token IDs give the native first-maximum tie rule.
        order=tl.sort((keys<<32)|i.to(tl.int64),descending=False)
        slots=(order&0xffffffff).to(tl.int32); ids=(order>>32).to(tl.int32)
        x=tl.load(V+slots,slots<M,-float('inf')).to(tl.float32)
        mask=(ids<N)&(x>=tl.load(Threshold))&(tl.abs(x)<float('inf'))
        req=tl.load(Mapping);seed=tl.load(Seeds+req);pos=tl.load(Pos)
        # Call the upstream JIT helper itself, not a new PRNG or reimplementation.
        value,idx=gumbel_noised_argmax(x,ids,mask,seed,pos,1.0,False,FP64,False)
        winner=tl.sum(tl.where(i==idx,ids,0),0)
        tl.store(Out,winner.to(tl.int64))
