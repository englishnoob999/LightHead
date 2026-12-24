"""A final-token proof for inconclusive, complete gathered TP2 packets.

The ordinary packet already carries exact native-rounded candidate values.
When top-p can split equal scores, the *support* may be ambiguous while the
draw is nevertheless unique. Dynamic serving accepts only a strictly highest
score (retained by any valid nucleus) that dominates every potentially retained
Gumbel score, or a strict top-k member when p==1. Fixed PyTorch verification
can additionally use the existing outward nucleus certificate contract. No
native top-p arithmetic or tie-order behavior discovered by a probe is needed.
"""
import triton as tr
import triton.language as tl
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax
from lighthead.bounds.directed.kernels import finite
from lighthead.native.lt_backend.stochastic_token import _nucleus_contains


@tr.jit
def _certify_packet_token(Keys,Values,Reason,Good,K,P,Temp,Mapping,Seeds,Pos,Tokens,Repaired,Force,Truncated,
                          C:tl.constexpr,N:tl.constexpr,B:tl.constexpr,
                          FP64:tl.constexpr,DYNAMIC:tl.constexpr,FIXED_P:tl.constexpr):
    row=tl.program_id(0)
    done=tl.full((),False,tl.int1)
    # Reason 1 is specifically a valid, complete packet whose ordinary
    # certificate was inconclusive. Packet-truncation and malformed rows
    # have already been marked reason 4 and may not enter this proof.
    if (tl.load(Reason+row)==1)&~tl.load(Force)&~tl.load(Truncated+row):
        j=tl.arange(0,B)
        keys=tl.load(Keys+row*C+j,j<C,N)
        v=tl.load(Values+row*C+j,j<C,-float('inf')).to(tl.float32)
        k=tl.load(K+row)
        if DYNAMIC:p=tl.load(P+row)
        else:p=FIXED_P
        req=tl.load(Mapping+row)
        temp=tl.load(Temp+req)
        valid=(j<C)&(keys>=0)&(keys<N)&finite(v)
        count=tl.sum(valid.to(tl.int32),0)
        if (k>=1)&(count>=k)&(temp>0.)&finite(temp)&(p>0.)&(p<=1.):
            s=tl.sort(tl.where(valid,v,-float('inf')),descending=True)
            kth=tl.max(tl.where(j==k-1,s,-float('inf')),0)
            top=tl.max(tl.where(valid,v,-float('inf')),0)
            # Include every observed cutoff tie, even when the native
            # exact-K policy selected a subset. The packet-completeness
            # guard ensures every native retained ID is present.
            possible=valid&(v>=kth)
            sole_support=tl.sum(possible.to(tl.int32),0)==k
            certain=possible&((v>kth)|sole_support)
            safe_keys=tl.where(possible,keys,0)
            seed=tl.load(Seeds+req);pos=tl.load(Pos+row)
            # Same upstream ID/seed RNG as normal sampling. Singleton axis
            # gives the actual noised score of each candidate independently,
            # without making an assumption about sort tie ordering.
            scores,_unused=gumbel_noised_argmax(v[None,:],safe_keys[None,:],
                possible[None,:],seed,pos,temp,False,FP64,False)
            numeric=tl.sum((possible&~finite(scores)).to(tl.int32),0)==0
            best=tl.max(tl.where(possible,scores,-float('inf')),0)
            winner=tl.min(tl.where(possible&(scores==best),j,B),0)
            other=possible&(j!=winner)
            upper_other=tl.max(tl.where(other,scores,-float('inf')),0)
            if numeric&(winner<B)&finite(best)&(best>upper_other):
                w=tl.sum(tl.where(j==winner,v,0.),0)
                # Strict rank is independent of top-k tie policy.
                contenders=tl.sum((valid&(j!=winner)&(v>=w)).to(tl.int32),0)
                if contenders<k:
                    keep=(p==1.)|(contenders==0)
                    if not DYNAMIC:
                        if ~keep:
                            # Exact endpoints, same checked PyTorch contract.
                            # Tied scores never inflate the guaranteed prefix.
                            keep=_nucleus_contains(v,v,possible,certain,j,winner,top,top,p,B)
                    if keep:
                        token=tl.sum(tl.where(j==winner,keys,0),0)
                        tl.store(Tokens+row,token.to(tl.int64))
                        tl.store(Good+row,True)
                        tl.store(Reason+row,0)
                        done=True
    tl.store(Repaired+row,done)


def repair_packet_tokens(sampler):
    m,c=sampler.keys.shape
    _certify_packet_token[(m,)](sampler.keys,sampler.scaled,sampler.reason,sampler.good,
        sampler.K,sampler.P if sampler.P is not None else sampler.K,
        sampler.temperature,sampler.mapping,sampler.seeds,sampler.pos,
        sampler.token,sampler.query_token_repair,sampler.force,sampler.query_truncated,c,sampler.n,tr.next_power_of_2(c),
        sampler.fp64,sampler.dynamic,sampler.p,num_warps=4,enable_fp_fusion=False)
