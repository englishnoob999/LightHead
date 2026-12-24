"""Conditional token certificate for ordinary finite-top-k/top-p sampling.

Carry stock-rounded FP16 intervals through the same temperature and Gumbel
arithmetic instead of demanding bitwise identical logits.  An accepted token
must be retained by every feasible top-k/top-p filter and strictly beat the
upper noised score of every other potentially retained token.  No approximate
logits are exposed to the sampler.  Unresolved rows use qualified Native union.

The stock accumulation, exp/cumsum and upstream sampler arithmetic assumptions
are the same as the directed head and compact PyTorch sampler proofs. This is
NOT suitable for speculative rejection probabilities or logprobs.
"""
import torch
import triton as tr
import triton.language as tl
from triton.language.extra import libdevice
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature, gumbel_noised_argmax
from lighthead.bounds.directed.kernels import finite
from lighthead.core.compact.kernels import add_lo,add_hi,mul_lo,mul_hi
from .greedy_direct import _bound_candidates
from .stochastic_direct import _plan


@tr.jit
def _nucleus_contains(lo,hi,possible,certain,slot,winner,top_lo,top_hi,p,
                      B:tl.constexpr):
    """Prove the winner survives ascending cumulative-probability masking.

    A strict lower interval ordering precedes the winner in every sort.
    Guaranteed top-k members contribute to a lower prefix mass; every possible
    top-k member contributes to an upper denominator.  Tied uncertain members
    never count toward the prefix.  The p_cut finite-precision allowance
    (expf, FP32 sum/division/cumsum) is then applied to these envelopes.
    """
    wlo=tl.sum(tl.where(slot==winner,lo,0.),0)
    prefix=certain&((hi<wlo)|(slot==winner))
    # The winner's inclusion in top-k was independently proven.
    prefix=prefix|(possible&(slot==winner))
    m=tl.sum(possible.to(tl.int32),0).to(tl.float64)
    # Stock subtracts its maximum in FP32 before expf; monotonic RN
    # subtraction yields an enclosure for each supported logit.
    dl=tl.where(prefix,tl.minimum(lo-top_hi,0.),0.)
    dh=tl.where(possible,tl.minimum(hi-top_lo,0.),0.)
    el=libdevice.exp(dl).to(tl.float64)
    eh=libdevice.exp(dh).to(tl.float64)
    u=tl.full((),2.0**-24,tl.float64)
    tiny=tl.full((),2.0**-126,tl.float64)
    zero=tl.full((),0.,tl.float64)
    one=tl.full((),1.,tl.float64)
    wl=tl.where(prefix,tl.maximum(zero,add_lo(el,-add_hi(mul_hi(el,16.*u),4.*tiny))),zero)
    wh=tl.where(possible,add_hi(eh,add_hi(mul_hi(eh,16.*u),4.*tiny)),zero)
    pl=tl.reduce(wl,0,add_lo);sh=tl.reduce(wh,0,add_hi)
    g=2.*m*u;under=2.*m*tiny
    denom_hi=add_hi(mul_hi(sh,one+g),under)
    err_lo=add_hi(mul_hi(m*tiny,one-g),under)
    target=tl.cast(tl.cast(1.0-p,tl.float32),tl.float64)
    rhs=mul_hi(denom_hi,add_hi(target,err_lo))
    lhs=mul_lo(mul_lo(pl,one-8.*u),one-g)
    return (denom_hi>0.)&(lhs>rhs)


@tr.jit
def certify_tokens(Keys,Lower,Upper,Count,Counts,ScreenBad,Force,Enabled,
                   K,P,Temp,Mapping,Seeds,Pos,Done,Tokens,
                   N:tl.constexpr,S:tl.constexpr,C:tl.constexpr,
                   B:tl.constexpr,FP64:tl.constexpr,DYNAMIC:tl.constexpr,
                   FIXED_P:tl.constexpr,Skip=None):
    row=tl.program_id(0)
    slot=tl.arange(0,B)
    terminal=tl.load(Count+row);count=terminal+S
    k=tl.load(K+row)
    temp=tl.load(Temp+row)
    if DYNAMIC:p=tl.load(P+row)
    else:p=FIXED_P
    candidate=((terminal>=0)&(count>=k)&(count<=C)&(k>=1)&
               (count==tl.load(Counts+row))&(tl.load(ScreenBad+row)==0)&
               ~tl.load(Force)&tl.load(Enabled)&(temp>0.)&finite(temp)&
               (p>0.)&(p<=1.))
    done=tl.full((),False,tl.int1) if Skip is None else tl.load(Skip+row)
    if candidate&~done:
        active=slot<count
        keys=tl.load(Keys+row*C+slot,active,N).to(tl.int32)
        lo=tl.load(Lower+row*C+slot,active,-float('inf')).to(tl.float32)
        hi=tl.load(Upper+row*C+slot,active,float('inf')).to(tl.float32)
        member=active&(keys>=0)&(keys<N)&finite(lo)&finite(hi)&(lo<=hi)
        sorted_keys=tl.sort(tl.where(member,keys,N))
        prev=tl.gather(sorted_keys,tl.maximum(slot-1,0),axis=0)
        duplicate=(slot>0)&(sorted_keys<N)&(sorted_keys==prev)
        complete=((tl.sum(member.to(tl.int32),0)==count)&
                  (tl.sum(duplicate.to(tl.int32),0)==0))
        if complete:
            sorted_lo=tl.sort(tl.where(member,lo,-float('inf')),descending=True)
            sorted_hi=tl.sort(tl.where(member,hi,-float('inf')),descending=True)
            kth_lo=tl.max(tl.where(slot==k-1,sorted_lo,-float('inf')),0)
            kth_hi=tl.max(tl.where(slot==k-1,sorted_hi,-float('inf')),0)
            # Include all possible cutoff ties. Strict rank proof below is
            # conservative even for backends cutting top-k ties.
            possible=member&(hi>=kth_lo)
            certain=member&((lo>kth_hi)|(count==k))
            top_lo=tl.max(tl.where(member,lo,-float('inf')),0)
            top_hi=tl.max(tl.where(member,hi,-float('inf')),0)
            req=tl.load(Mapping+row)
            seed=tl.load(Seeds+req);pos=tl.load(Pos+row)
            safe_keys=tl.where(possible,keys,0)
            # The upstream helper reduces axis 0. A singleton leading axis
            # yields each lane's actual noised score, including FP32/64
            # rounding and native token-ID RNG. Check *every* possible lane
            # for nonfinite noise, not merely the argmax of a partial block.
            lscore,_li=gumbel_noised_argmax(lo[None,:],safe_keys[None,:],
                possible[None,:],seed,pos,temp,False,FP64,False)
            hscore,_ui=gumbel_noised_argmax(hi[None,:],safe_keys[None,:],
                possible[None,:],seed,pos,temp,False,FP64,False)
            numeric=tl.sum((possible&(~finite(lscore)|~finite(hscore)|(lscore>hscore))).to(tl.int32),0)==0
            best=tl.max(tl.where(possible,lscore,-float('inf')),0)
            winner=tl.min(tl.where(possible&(lscore==best),slot,B),0)
            other=possible&(slot!=winner)
            upper_other=tl.max(tl.where(other,hscore,-float('inf')),0)
            if numeric&(winner<B)&finite(best)&(best>upper_other):
                wlo=tl.sum(tl.where(slot==winner,lo,0.),0)
                # At most k-1 OTHER tokens could equal or exceed its lower
                # endpoint. No unproven top-k tie selection is required.
                contenders=tl.sum((member&(slot!=winner)&(hi>=wlo)).to(tl.int32),0)
                if contenders<k:
                    highest=contenders==0
                    keep=(p==1.)|highest
                    if ~keep:
                        keep=_nucleus_contains(lo,hi,possible,certain,slot,winner,top_lo,top_hi,p,B)
                    if keep:
                        key=tl.sum(tl.where(slot==winner,keys,0),0)
                        tl.store(Tokens+row,key.to(tl.int64))
                        done=True
    tl.store(Done+row,done)


def direct_tokens(path,state,if_body,cap,*,reuse_seed_bounds=False):
    """Return (done, token); no caller may use endpoint values as logits."""
    x,h=path.x,path.head
    m,d=x.shape;n=h.n;s=path.seed_count
    sampler=path.sampler
    dev=x.device
    keys=torch.empty((m,cap),device=dev,dtype=torch.int32)
    lower=torch.empty((m,cap),device=dev,dtype=torch.float32)
    upper=torch.empty_like(lower)
    early=state.get("early_tokens")
    done=torch.zeros(m,device=dev,dtype=torch.bool) if early is None else early[0].clone()
    tokens=torch.zeros(m,device=dev,dtype=torch.int64) if early is None else early[1].clone()
    enabled=path.enabled[-1:]
    force=path.force|sampler.force
    flag=torch.empty((),device=dev,dtype=torch.bool)
    _plan[(1,)](state['terminal'],state['counts'],state['bad'],force,enabled,
        flag,m,s,cap,tr.next_power_of_2(m),num_warps=1)
    bd=tr.next_power_of_2(d)
    tile=min(4,max(1,8192//bd));cta=min(32,tr.cdiv(cap,tile))
    def direct():
        _bound_candidates[(cta,m)](
            x,h.w,state['hn'],h.wn,state['seed'],state['seed_lower'],
            state['seed_upper'],state['terminal_ids'],state['terminal'],
            state['counts'],state['mask'],state['lower'],state['upper'],
            state['bad'],done,force,enabled,keys,keys,lower,upper,
            n,d,s,cap,h.acc,bd,tile,cta,False,REUSE_SEED=reuse_seed_bounds,
            num_warps=4,enable_fp_fusion=False)
        # Same installed temperature implementation as the stock path;
        # applying it to interval endpoints encloses the monotone result.
        if sampler.dynamic or sampler.temp!=1.:
            apply_temperature(lower,sampler.mapping,sampler.temperature)
            apply_temperature(upper,sampler.mapping,sampler.temperature)
        certify_tokens[(m,)](keys,lower,upper,state['terminal'],state['counts'],state['bad'],
            force,enabled,sampler.K,sampler.P if sampler.P is not None else sampler.K,
            sampler.temperature,sampler.mapping,sampler.seeds,sampler.pos,done,tokens,
            n,s,cap,tr.next_power_of_2(cap),sampler.fp64,sampler.dynamic,sampler.p,
            Skip=early[0] if early is not None else None,num_warps=4,enable_fp_fusion=False)
    if_body(flag,direct)
    return done,tokens
