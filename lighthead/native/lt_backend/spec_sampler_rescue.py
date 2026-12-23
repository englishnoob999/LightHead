"""Reuse complete candidate packets when only stochastic verification failed.

Keep all cutoff ties at original vocabulary IDs. Reconstruct a small number
of sparse full-width rows for the *installed* native filter/rejection kernel,
not a new LM-head projection. Proven filtered packets bypass the filter result.
Unproven heads, overflowing packets, and excess rescue rows remain dense.
"""
import torch
import triton as tr
import triton.language as tl

from lighthead.sampling.kernels import scatter
from .spec_compact_path import filter_scaled,native_filtered_row_results,_scatter_results
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature


@tr.jit
def _plan(Available,Done,Force,Enabled,ActualM,Ids,Count,Run,
          M:tl.constexpr,Q:tl.constexpr,B:tl.constexpr):
    r=tl.arange(0,B)
    active=(r<M)&(r<tl.load(ActualM))
    needed=active&tl.load(Available+r,active,False)&~tl.load(Done+r,active,True)
    needed=needed&~tl.load(Force)&tl.load(Enabled)
    n=tl.sum(needed.to(tl.int32),0)
    run=(n>0)&(n<=Q)
    ordered=tl.sort(tl.where(needed,r,M),descending=False)
    # Pad with the first selected real row; use row zero only on warmup
    # or a disabled body. All stores are separately bounded by Count.
    first=tl.min(ordered,0)
    ids=tl.where(run,tl.where(ordered<M,ordered,first),0)
    tl.store(Ids+r,ids.to(tl.int64),r<Q)
    tl.store(Count,tl.where(run,n,0))
    tl.store(Run,run)


@tr.jit
def _commit(Ids,Count,Keys,Pre,Filtered,UseCert,K,PacketScaled,Done,Counter,
            N:tl.constexpr,C:tl.constexpr,B:tl.constexpr,TIE_POLICY:tl.constexpr):
    slot=tl.program_id(0)
    if slot<tl.load(Count):
        row=tl.load(Ids+slot)
        i=tl.arange(0,B)
        token=tl.load(Keys+row*C+i,i<C,N)
        valid=(i<C)&(token>=0)&(token<N)
        before=tl.load(Pre+slot*C+i,i<C,-float('inf'))
        v=tl.load(Filtered+slot*N+token,valid,-float('inf'))
        kept=valid&(tl.abs(v)<float('inf'))
        nk=tl.sum(kept.to(tl.int32),0)
        safe=(nk>0)&(tl.sum((valid&~kept&(v!=-float('inf'))).to(tl.int32),0)==0)
        safe=safe&(tl.sum((kept&(v!=before)).to(tl.int32),0)==0)
        if ~tl.load(UseCert+slot):
            # Native full-width filtering of sparse raw logits is valid when
            # it retains a monotone score prefix. An unstable sort can split
            # equal top-p scores differently after lower logits are removed.
            # Only the known exact-K/ascending-ID cutoff split is safe.
            low=tl.min(tl.where(kept,before,float('inf')),0)
            high=tl.max(tl.where(valid&~kept,before,-float('inf')),0)
            split_ok=False
            if TIE_POLICY==1:
                max_kept_id=tl.max(tl.where(kept&(before==low),token,-1),0)
                min_dropped_id=tl.min(tl.where(valid&~kept&(before==low),token,N),0)
                split_ok=(nk==tl.load(K+row))&(max_kept_id<min_dropped_id)
            safe=safe&((low>high)|((low==high)&split_ok))
        if safe:
            tl.store(PacketScaled+row*C+i,v,i<C)
            tl.store(Done+row,True)
            tl.atomic_add(Counter,1,sem='relaxed')


def finish_sampler(path,if_body,done):
    """One flat CUDA conditional; no CPU synchronization or weight reads."""
    if not path.spec_candidate_rescue:return
    m,n=path.m,path.n
    q=min(m,8)
    c=path.spec_packet_cap;dev=path.x.device
    ids=torch.zeros(q,device=dev,dtype=torch.long)
    count=torch.zeros((),device=dev,dtype=torch.int32)
    run=torch.zeros((),device=dev,dtype=torch.bool)
    _plan[(1,)](path.spec_packet_available,done,path.force,path.spec_sampler_rescue_enabled,
        path.spec_actual_m,ids,count,run,m,q,tr.next_power_of_2(m),num_warps=1)

    def rescue():
        keys=path.spec_packet_keys[ids]
        # The warmup executes all bodies without consulting their predicates.
        # Supply a valid dummy row for a skipped body, never all -inf.
        keys=torch.where(run,keys,torch.full_like(keys,n))
        raw=torch.full((q,n),-torch.inf,device=dev,dtype=path.x.dtype)
        raw[:,:path.spec_max_k].masked_fill_(~run,0.)
        scatter[(tr.cdiv(c,128),q)](keys,path.spec_packet_raw[ids],raw,n,c,128,num_warps=4)
        temp=path.spec_temperature[ids]
        z=raw.float()
        mapping=torch.arange(q,device=dev,dtype=torch.int32)
        apply_temperature(z,mapping,temp)
        pre=z.gather(1,keys.long().clamp(0,n-1))
        z=filter_scaled(z,path.spec_k[ids],path.spec_p[ids],owner=path)
        # When top-p was proven and only acceptance was uncertain, use
        # exactly the already-certified filtered values. For a split tie
        # or uncertain cutoff, use the installed native filter's result.
        certified=torch.full_like(z,-torch.inf)
        scatter[(tr.cdiv(c,128),q)](keys,path.spec_packet_scaled[ids],certified,n,c,128,num_warps=4)
        use_cert=path.spec_packet_filtered[ids]&run
        z=torch.where(use_cert[:,None],certified,z)
        a,t=native_filtered_row_results(z,temp,path.spec_next_draft[ids],
            path.spec_seeds[ids],path.spec_positions[ids],path.fp64)
        _scatter_results[(1,)](ids,count,run,a,t,path.spec_accept,path.spec_token,
                                q,tr.next_power_of_2(q),num_warps=1)
        _commit[(q,)](ids,count,path.spec_packet_keys,pre,z,use_cert,path.spec_k,
                     path.spec_packet_scaled,done,path.spec_sampler_rescue_count,
                     n,c,tr.next_power_of_2(c),path.spec_native_ties,num_warps=4)
    if_body(run,rescue)
