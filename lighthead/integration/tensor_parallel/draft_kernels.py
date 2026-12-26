"""Greedy draft winner packets: one FP16 score and mapped token per shard."""
import torch
import triton as tr
import triton.language as tl

from lighthead.bounds.directed.kernels import finite


@tr.jit
def _word(token,score):
    bits=score.to(tl.float16,fp_downcast_rounding='rtne').to(tl.int16,bitcast=True)
    return (token.to(tl.int64)<<16)|(bits.to(tl.int64)&65535)


@tr.jit
def _score(word):
    return (word&65535).to(tl.int16).to(tl.float16,bitcast=True).to(tl.float32)


@tr.jit
def _choose(Key,Lo,Hi,Active,Good,Count,I,N:tl.constexpr):
    # Full survivor cardinality and uniqueness are essential: otherwise a
    # missing or duplicated candidate could hide a larger/tied stock logit.
    ordered=tl.sort(tl.where(Good,Key,2147483647).to(tl.int32))
    prev=tl.gather(ordered,tl.maximum(I-1,0),axis=0)
    duplicate=(I>0)&(ordered<2147483647)&(ordered==prev)
    exact=Good&(Lo==Hi)&(Lo==Lo.to(tl.float16).to(tl.float32))
    best=tl.max(tl.where(exact,Lo,-float('inf')),axis=0)
    winner=tl.min(tl.where(exact&(Lo==best),Key,2147483647),axis=0)
    rival=Good&(Key!=winner)&((Hi>best)|((Hi==best)&(Key<winner)))
    ok=(tl.sum(Good.to(tl.int32),0)==Count)&(tl.sum((Active&~Good).to(tl.int32),0)==0)
    ok &= (tl.sum(duplicate.to(tl.int32),0)==0)&(winner<N)&finite(best)&(tl.sum(rival.to(tl.int32),0)==0)
    return tl.where(ok,_word(winner,best),-1)


@tr.jit
def interval_packet(Seed,SL,SU,Terminal,Count,Counts,Lower,Upper,Mask,Bad,Targets,
                    Force,Actual,Packet,Done,N:tl.constexpr,V:tl.constexpr,S:tl.constexpr,
                    C:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0)
    ct=tl.load(Count+row)
    word=tl.full((),-1,tl.int64)
    if (row<tl.load(Actual))&~tl.load(Force)&(tl.load(Bad+row)==0)&(ct>=0)&(ct+S<=C)&(ct+S==tl.load(Counts+row)):
        i=tl.arange(0,B)
        seed=i<S
        term=(i>=S)&(i<S+ct)
        active=seed|term
        key=tl.where(seed,tl.load(Seed+row*S+i,seed,N),tl.load(Terminal+row*N+i-S,term,N)).to(tl.int64)
        valid=active&(key>=0)&(key<N)
        keep=tl.load(Mask+row*N+key,valid,False)
        lo=tl.where(seed,tl.load(SL+row*S+i,seed,0.),tl.load(Lower+row*N+key,term&valid,0.).to(tl.float32))
        hi=tl.where(seed,tl.load(SU+row*S+i,seed,0.),tl.load(Upper+row*N+key,term&valid,0.).to(tl.float32))
        token=tl.load(Targets+key,valid,2147483647)
        good=valid&keep&finite(lo)&finite(hi)&(lo<=hi)&(token>=0)&(token<V)
        word=_choose(token,lo,hi,active,good,ct+S,i,V)
    tl.store(Packet+row,word)
    tl.store(Done+row,(word>=0)|(row>=tl.load(Actual)))


@tr.jit
def exact_packet(Keys,Lower,Upper,Count,Counts,Bad,Actual,Force,Packet,Done,
                 V:tl.constexpr,S:tl.constexpr,C:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0)
    ct=tl.load(Count+row)
    if (row<tl.load(Actual))&~tl.load(Done+row)&~tl.load(Force)&(tl.load(Bad+row)==0)&(ct>=0)&(ct+S<=C)&(ct+S==tl.load(Counts+row)):
        i=tl.arange(0,B)
        active=i<ct+S
        token=tl.load(Keys+row*C+i,active,2147483647)
        lo=tl.load(Lower+row*C+i,active,-float('inf'))
        hi=tl.load(Upper+row*C+i,active,float('inf'))
        good=active&(token>=0)&(token<V)&finite(lo)&finite(hi)&(lo<=hi)
        word=_choose(token,lo,hi,active,good,ct+S,i,V)
        tl.store(Packet+row,word)
        tl.store(Done+row,word>=0)


@tr.jit
def dense_partial(Logits,Targets,Packet,PV,PI,N:tl.constexpr,STRIDE:tl.constexpr,
                  PARTS:tl.constexpr,B:tl.constexpr,TOKEN_ONLY:tl.constexpr=False):
    row=tl.program_id(0);part=tl.program_id(1)
    if TOKEN_ONLY or tl.load(Packet+row)<0:
        j=part*B+tl.arange(0,B)
        value=tl.load(Logits+row*STRIDE+j,j<N,-float('inf')).to(tl.float32)
        value=tl.where(value!=value,-float('inf'),value)
        token=tl.load(Targets+j,j<N,2147483647)
        best=tl.max(value,axis=0)
        winner=tl.min(tl.where((j<N)&(value==best),token,2147483647),axis=0)
        tl.store(PV+row*PARTS+part,best)
        tl.store(PI+row*PARTS+part,winner)


@tr.jit
def dense_finish(Packet,PV,PI,PARTS:tl.constexpr,B:tl.constexpr,TOKEN_ONLY:tl.constexpr=False):
    row=tl.program_id(0)
    if TOKEN_ONLY or tl.load(Packet+row)<0:
        j=tl.arange(0,B)
        val=tl.load(PV+row*PARTS+j,j<PARTS,-float('inf'))
        ids=tl.load(PI+row*PARTS+j,j<PARTS,2147483647)
        best=tl.max(val,axis=0)
        winner=tl.min(tl.where((j<PARTS)&(val==best),ids,2147483647),axis=0)
        # All -inf (including NaNs) in both shards reproduces greedy_argmax's
        # first index in the full target vocabulary, even if unmapped.
        token=tl.where(best==-float('inf'),0,winner)
        if TOKEN_ONLY:
            tl.store(Packet+row,token.to(tl.int64))
        else:
            tl.store(Packet+row,_word(token,best))


@tr.jit
def merge(Packet,Tokens,M:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    a=tl.load(Packet+i*2,i<M,0)
    b=tl.load(Packet+i*2+1,i<M,0)
    av=_score(a);bv=_score(b)
    ai=a>>16;bi=b>>16
    out=tl.where(av>bv,ai,tl.where(bv>av,bi,tl.minimum(ai,bi)))
    tl.store(Tokens+i,out,i<M)


def _dense_reduce(logits,targets,packet,*,token_only):
    m=packet.numel();n=targets.numel();parts=tr.cdiv(n,1024)
    if logits.shape[0]!=m or logits.shape[1]<n or logits.stride(1)!=1:
        raise ValueError('draft dense logit shape')
    pv=torch.empty((m,parts),device=logits.device,dtype=torch.float32)
    pi=torch.empty((m,parts),device=logits.device,dtype=torch.int32)
    if token_only:
        dense_partial[(m,parts)](logits,targets,packet,pv,pi,n,logits.stride(0),parts,1024,TOKEN_ONLY=True,num_warps=4)
        dense_finish[(m,)](packet,pv,pi,parts,tr.next_power_of_2(parts),TOKEN_ONLY=True,num_warps=4)
    else:
        dense_partial[(m,parts)](logits,targets,packet,pv,pi,n,logits.stride(0),parts,1024,num_warps=4)
        dense_finish[(m,)](packet,pv,pi,parts,tr.next_power_of_2(parts),num_warps=4)


def dense_winners(logits,targets,packet):
    _dense_reduce(logits,targets,packet,token_only=False)


def dense_tokens(logits,targets,tokens):
    """Exact local mapped argmax, no packet initialization or score packing.

    Compare stored FP16/BF16 logits in FP32; ties use the lowest target ID.
    The length of targets is the logical vocabulary, including no padding.
    """
    _dense_reduce(logits,targets,tokens,token_only=True)


def merge_packets(packet):
    if packet.ndim!=2 or packet.shape[1]!=2 or packet.dtype!=torch.int64:
        raise ValueError('draft winner packet shape')
    m=packet.shape[0]
    result=torch.empty(m,device=packet.device,dtype=torch.int64)
    merge[(tr.cdiv(m,128),)](packet.contiguous(),result,m,128,num_warps=4)
    return result
