"""Sort-free over the vocabulary survivors: conservative seed-winner proof.

Only the small seed set is sorted. The full initial list is scanned once for
upper Gumbel scores and rank contenders. No nonseed dot-product is evaluated.
The prefix-mass bound uses the guaranteed top-k order statistics of seed
lower endpoints; it does not assume an exact-k tie policy.
"""
import triton as tr
import triton.language as tl
from triton.language.extra import libdevice
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax
from lighthead.bounds.directed.kernels import finite
from lighthead.core.compact.kernels import add_lo,add_hi,mul_lo,mul_hi


@tr.jit
def _suffix_mass_upper(hi,suffix,top_lo):
    dh=tl.where(suffix,tl.minimum(hi-top_lo,0.),0.)
    eh=libdevice.exp(dh).to(tl.float64)
    u=tl.full((),2.0**-24,tl.float64)
    tiny=tl.full((),2.0**-126,tl.float64)
    zero=tl.full((),0.,tl.float64)
    wh=tl.where(suffix,add_hi(eh,add_hi(mul_hi(eh,16.*u),4.*tiny)),zero)
    return tl.reduce(wh,0,add_hi)


@tr.jit
def _prefix_mass_proof(seed_ranked,seed_slot,wlo,k,r,top_hi,p,m,sh):
    # True descending ranks r+1...k-1 must be strictly below the winner,
    # and their logits dominate the corresponding sorted seed lower bounds.
    prefix=(seed_slot>r)&(seed_slot<k)
    dl=tl.where(prefix,tl.minimum(seed_ranked-top_hi,0.),0.)
    el=libdevice.exp(dl).to(tl.float64)
    ew=libdevice.exp(tl.minimum(wlo-top_hi,0.)).to(tl.float64)
    u=tl.full((),2.0**-24,tl.float64)
    tiny=tl.full((),2.0**-126,tl.float64)
    zero=tl.full((),0.,tl.float64)
    one=tl.full((),1.,tl.float64)
    wl=tl.where(prefix,tl.maximum(zero,add_lo(el,-add_hi(mul_hi(el,16.*u),4.*tiny))),zero)
    ww=tl.maximum(zero,add_lo(ew,-add_hi(mul_hi(ew,16.*u),4.*tiny)))
    pl=add_lo(tl.reduce(wl,0,add_lo),ww)
    # A >= pl, B <= sh. The conservative prefix fraction increases in A
    # and decreases in B; keep the same finite-precision allowance.
    g=2.*m*u;under=2.*m*tiny
    denom_hi=add_hi(mul_hi(add_hi(pl,sh),one+g),under)
    err_lo=add_hi(mul_hi(m*tiny,one-g),under)
    target=tl.cast(tl.cast(1.0-p,tl.float32),tl.float64)
    rhs=mul_hi(denom_hi,add_hi(target,err_lo))
    lhs=mul_lo(mul_lo(pl,one-8.*u),one-g)
    return (denom_hi>0.)&(lhs>rhs)


@tr.jit
def _prefix_proof(seed_ranked,seed_slot,hi,suffix,wlo,k,r,top_lo,top_hi,p,m):
    sh=_suffix_mass_upper(hi,suffix,top_lo)
    return _prefix_mass_proof(seed_ranked,seed_slot,wlo,k,r,top_hi,p,m,sh)


@tr.jit
def certify_initial_fast(Keys,Lower,Upper,Count,Counts,ScreenBad,Force,Enabled,
                         K,P,Temp,Mapping,Seeds,Pos,Done,Tokens,
                         N:tl.constexpr,S:tl.constexpr,C:tl.constexpr,
                         B:tl.constexpr,BS:tl.constexpr,FP64:tl.constexpr,
                         DYNAMIC:tl.constexpr,FIXED_P:tl.constexpr):
    row=tl.program_id(0)
    count=tl.load(Count+row)+S
    k=tl.load(K+row)
    temp=tl.load(Temp+row)
    if DYNAMIC:p=tl.load(P+row)
    else:p=FIXED_P
    done=tl.full((),False,tl.int1)
    candidate=((count>=S)&(count<=C)&(k>=1)&(k<=S)&
               (count==tl.load(Counts+row))&(tl.load(ScreenBad+row)==0)&
               ~tl.load(Force)&tl.load(Enabled)&(temp>0.)&finite(temp)&
               (p>0.)&(p<=1.))
    if candidate:
        j=tl.arange(0,BS)
        sk=tl.load(Keys+row*C+j,j<S,N)
        sl=tl.load(Lower+row*C+j,j<S,-float('inf'))
        su=tl.load(Upper+row*C+j,j<S,float('inf'))
        seed_ok=(j<S)&(sk>=0)&(sk<N)&finite(sl)&finite(su)&(sl<=su)
        ranked=tl.sort(tl.where(seed_ok,sl,-float('inf')),descending=True)
        kth=tl.max(tl.where(j==k-1,ranked,-float('inf')),0)
        sp=seed_ok&(su>=kth)
        req=tl.load(Mapping+row);seed=tl.load(Seeds+req);pos=tl.load(Pos+row)
        lscore,seed_argmax=gumbel_noised_argmax(sl[None,:],tl.where(sp,sk,0)[None,:],
                                    sp[None,:],seed,pos,temp,False,FP64,False)
        best=tl.max(tl.where(sp,lscore,-float('inf')),0)
        win=tl.min(tl.where(sp&(lscore==best),j,BS),0)
        wlo=tl.sum(tl.where(j==win,sl,0.),0)
        wkey=tl.sum(tl.where(j==win,sk,0),0)
        i=tl.arange(0,B)
        active=i<count
        keys=tl.load(Keys+row*C+i,active,N)
        hi=tl.load(Upper+row*C+i,active,float('inf'))
        lo=tl.load(Lower+row*C+i,active,-float('inf'))
        member=active&(keys>=0)&(keys<N)&finite(hi)&finite(lo)&(lo<=hi)
        possible=member&(hi>=kth)
        other=possible&(i!=win)
        suffix=other&(hi>=wlo)
        r=tl.sum(suffix.to(tl.int32),0)
        # Unique IDs were checked by the bitset during packing. Reject any
        # invalid endpoint, even if it would have been outside top-k.
        complete=(tl.sum(member.to(tl.int32),0)==count)&(tl.sum(seed_ok.to(tl.int32),0)==S)
        numeric=tl.sum((sp&~finite(lscore)).to(tl.int32),0)==0
        if complete&numeric&finite(kth)&finite(best)&(win<BS)&(r<k):
            hscore,upper_argmax=gumbel_noised_argmax(hi[None,:],tl.where(possible,keys,0)[None,:],
                                        possible[None,:],seed,pos,temp,False,FP64,False)
            numeric=tl.sum((possible&~finite(hscore)).to(tl.int32),0)==0
            upper_other=tl.max(tl.where(other,hscore,-float('inf')),0)
            if numeric&(best>upper_other):
                keep=(p==1.)|(r==0)
                if ~keep:
                    top_lo=tl.max(tl.where(seed_ok,sl,-float('inf')),0)
                    top_hi=tl.max(tl.where(possible,hi,-float('inf')),0)
                    m=tl.sum(possible.to(tl.int32),0).to(tl.float64)
                    keep=_prefix_proof(ranked,j,hi,suffix,wlo,k,r,top_lo,top_hi,p,m)
                if keep:
                    tl.store(Tokens+row,wkey.to(tl.int64))
                    done=True
    tl.store(Done+row,done)
