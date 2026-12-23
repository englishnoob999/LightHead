"""Token-only one-hot standard rejection on already filtered FP32 logits.

Temperature has already been applied. Original token IDs key native RNG.
Compact LSE is not bitwise identical to the native vocabulary-block reduction:
near-boundary decisions are deliberately unclaimed for dense/native rescue.
"""
import torch
import triton as tr
import triton.language as tl
from vllm.v1.worker.gpu.sample.gumbel import tl_rand32, gumbel_noised_argmax

@tr.jit
def _compact(Keys,Logits,Draft,Seeds,Positions,Temps,Eligible,Accept,Token,Certain,
             N:tl.constexpr,C:tl.constexpr,B:tl.constexpr,FP64:tl.constexpr):
    r=tl.program_id(0)
    if tl.load(Eligible+r):
        tl.store(Certain+r,False)
        i=tl.arange(0,B)
        k=tl.load(Keys+r*C+i,i<C,N).to(tl.int64)
        z=tl.load(Logits+r*C+i,i<C,-float('inf')).to(tl.float32)
        valid=(i<C)&(k>=0)&(k<N)
        finite=(tl.abs(z)<float('inf'))
        good=valid&finite
        malformed=(i<C)&(~(z==-float('inf')))&~good
        # Native max breaks ties by original token ID, not compact slot.
        order=tl.sort((tl.where(good,k,N)<<32)|i.to(tl.int64),descending=False)
        ids=order>>32
        slot=(order&0xffffffff).to(tl.int32)
        scores=tl.gather(z,slot,axis=0)
        mask=ids<N
        scores=tl.where(mask,scores,-float('inf'))
        prev=tl.gather(ids,tl.maximum(i-1,0),axis=0)
        dup=(i>0)&mask&(ids==prev)
        d=tl.load(Draft+r)
        seed=tl.load(Seeds+r)
        pos=tl.load(Positions+r)
        temp=tl.load(Temps+r).to(tl.float32)
        m=tl.max(scores,0)
        supported=tl.sum(mask.to(tl.int32),0)
        ok=(supported>0)&(tl.sum(malformed.to(tl.int32),0)==0)&(tl.sum(dup.to(tl.int32),0)==0)
        ok &= (d>=-1)&(d<N)&(temp>=0)&(temp<float('inf'))
        accepted=tl.full((),False,tl.int1)
        stable=tl.full((),True,tl.int1)
        if temp==0.:
            arg=tl.min(tl.where(mask&(scores==m),ids,N),0)
            accepted=(d>=0)&(d==arg)
        else:
            dl=tl.max(tl.where(mask&(ids==d),scores,-float('inf')),0)
            if d>=0 and dl>-float('inf'):
                lse=m+tl.log(tl.sum(tl.exp(scores-m),0))
                logu=tl.log(tl_rand32(seed,pos,includes_zero=False))
                logp=dl-lse
                accepted=logp>logu
                # Deliberately conservative empirical margin for FP32 native
                # block-vs-compact reduction/transcendental differences.
                margin=0.001+0.00001*(tl.abs(m)+tl.abs(dl)+tl.abs(lse)+tl.abs(logu))
                stable=tl.abs(logp-logu)>margin
        residual=mask&((temp==0.)|(d<0)|(ids!=d))
        v,idx=gumbel_noised_argmax(tl.where(residual,scores,-float('inf')),
            ids,residual,seed,pos,temp,False,FP64,False)
        winner=tl.sum(tl.where(i==idx,ids,0),0)
        # A deterministic one-token support can have no residual. Its
        # replacement is irrelevant if accepted; otherwise route native.
        usable=(winner<N)&(v>-float('inf'))&(v<float('inf'))
        tl.store(Accept+r,accepted)
        tl.store(Token+r,tl.where(usable,winner,-1))
        tl.store(Certain+r,ok&stable&(accepted|usable))

@tr.jit
def _dense_stats(Logits,Draft,Seeds,Positions,Temps,Eligible,Max,Sum,Arg,Good,
                 N:tl.constexpr,NB:tl.constexpr,B:tl.constexpr):
    r=tl.program_id(0)
    block=tl.program_id(1)
    if tl.load(Eligible+r):
        i=block*B+tl.arange(0,B)
        z=tl.load(Logits+r*N+i,i<N,-float('inf')).to(tl.float32)
        m,idx=tl.max(z,axis=0,return_indices=True)
        total=tl.where(m>float('-inf'),tl.sum(tl.exp(z-m)),0.)
        good=tl.sum(((i<N)&((z!=z)|(z==float('inf')))).to(tl.int32),0)==0
        tl.store(Max+r*NB+block,m)
        tl.store(Sum+r*NB+block,total)
        tl.store(Arg+r*NB+block,block*B+idx)
        tl.store(Good+r*NB+block,good)

@tr.jit
def _dense_accept(Logits,Draft,Seeds,Positions,Temps,Eligible,Max,Sum,Arg,Good,Accept,Certain,
                  N:tl.constexpr,NB:tl.constexpr,B:tl.constexpr):
    r=tl.program_id(0)
    if tl.load(Eligible+r):
        i=tl.arange(0,B)
        mx=tl.load(Max+r*NB+i,i<NB,-float('inf'))
        su=tl.load(Sum+r*NB+i,i<NB,0.)
        good=tl.load(Good+r*NB+i,i<NB,True)
        m=tl.max(mx,0)
        d=tl.load(Draft+r)
        temp=tl.load(Temps+r).to(tl.float32)
        seed=tl.load(Seeds+r)
        pos=tl.load(Positions+r)
        accepted=tl.full((),False,tl.int1)
        if d>=0 and d<N:
            if temp==0.:
                b=tl.argmax(mx,0)
                winner=tl.load(Arg+r*NB+b)
                accepted=d==winner
            else:
                # Same operation ordering as native _compute_global_logsumexp.
                lse=m+tl.log(tl.sum(su*tl.exp(mx-m)))
                dl=tl.load(Logits+r*N+d).to(tl.float32)
                accepted=(dl-lse)>tl.log(tl_rand32(seed,pos,includes_zero=False))
        ok=(tl.sum((~good).to(tl.int32),0)==0)&(m>-float('inf'))&(m<float('inf'))&(d>=-1)&(d<N)&(temp>=0)&(temp<float('inf'))
        tl.store(Accept+r,accepted)
        tl.store(Certain+r,ok)

@tr.jit
def _dense_draw(Logits,Draft,Seeds,Positions,Temps,Eligible,Max,Arg,
                N:tl.constexpr,NB:tl.constexpr,B:tl.constexpr,FP64:tl.constexpr):
    r=tl.program_id(0)
    block=tl.program_id(1)
    if tl.load(Eligible+r):
        i=block*B+tl.arange(0,B)
        z=tl.load(Logits+r*N+i,i<N,-float('inf')).to(tl.float32)
        d=tl.load(Draft+r)
        temp=tl.load(Temps+r).to(tl.float32)
        seed=tl.load(Seeds+r)
        pos=tl.load(Positions+r)
        residual=(i<N)&((temp==0.)|(d<0)|(i!=d))
        z=tl.where(residual,z,-float('inf'))
        # Native Gumbel noise uses the full vocabulary mask even on the
        # excluded draft token (its input is -inf).
        value,idx=gumbel_noised_argmax(z,i,i<N,seed,pos,temp,False,FP64,False)
        tl.store(Max+r*NB+block,value)
        tl.store(Arg+r*NB+block,block*B+idx)

@tr.jit
def _dense_finish(Eligible,Max,Arg,Accept,Token,Certain,NB:tl.constexpr,B:tl.constexpr):
    r=tl.program_id(0)
    if tl.load(Eligible+r):
        i=tl.arange(0,B)
        z=tl.load(Max+r*NB+i,i<NB,-float('inf'))
        z=tl.where(z!=z,-float('inf'),z)
        b=tl.argmax(z,0)
        token=tl.load(Arg+r*NB+b)
        tl.store(Token+r,token)
        # All -inf residual is possible only for an already accepted
        # one-token support; otherwise delegate to full native rejection.
        ok=tl.load(Certain+r)&(tl.load(Accept+r)|(tl.max(z,0)>-float('inf')))
        tl.store(Certain+r,ok)


def _outputs(filtered,out):
    if out is not None:return out
    m=filtered.shape[0];dev=filtered.device
    return (torch.zeros(m,device=dev,dtype=torch.bool),
            torch.full((m,),-1,device=dev,dtype=torch.int64),
            torch.zeros(m,device=dev,dtype=torch.bool))


def compact_verify(keys,filtered,draft,seeds,positions,temps,eligible,vocab,use_fp64=False,out=None):
    """Claim eligible rows only; ineligible outputs remain unchanged."""
    m,c=filtered.shape
    out=_outputs(filtered,out)
    _compact[(m,)](keys,filtered,draft,seeds,positions,temps,eligible,*out,
                    vocab,c,tr.next_power_of_2(c),bool(use_fp64),num_warps=4)
    return out


def dense_verify(filtered,draft,seeds,positions,temps,eligible,use_fp64=False,out=None):
    """Native-sized block reductions for row-selective dense rescue.

    Input is already filtered. Nonfinite/degenerate invalid rows remain
    uncertain and must be delegated to the full upstream rejection sampler.
    """
    m,n=filtered.shape;dev=filtered.device
    out=_outputs(filtered,out)
    nb=tr.cdiv(n,8192)
    mx=torch.empty((m,nb),device=dev,dtype=torch.float32)
    su=torch.empty_like(mx);arg=torch.empty((m,nb),device=dev,dtype=torch.int32)
    good=torch.empty((m,nb),device=dev,dtype=torch.bool)
    _dense_stats[(m,nb)](filtered,draft,seeds,positions,temps,eligible,mx,su,arg,good,n,nb,8192,num_warps=4)
    _dense_accept[(m,)](filtered,draft,seeds,positions,temps,eligible,mx,su,arg,good,
                       out[0],out[2],n,nb,tr.next_power_of_2(nb),num_warps=1)
    nb=tr.cdiv(n,1024)
    mx=torch.empty((m,nb),device=dev,dtype=torch.float64 if use_fp64 else torch.float32)
    arg=torch.empty((m,nb),device=dev,dtype=torch.int32)
    _dense_draw[(m,nb)](filtered,draft,seeds,positions,temps,eligible,mx,arg,n,nb,1024,bool(use_fp64),num_warps=4)
    _dense_finish[(m,)](eligible,mx,arg,*out,nb,tr.next_power_of_2(nb),num_warps=1)
    return out
