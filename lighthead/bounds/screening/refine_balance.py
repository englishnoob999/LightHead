"""Persistent CTA queue for default two/three-plane progressive refinement.

A GPU-only prefix planner packs row-local candidate chunks across all active
rows. Idle CTAs exit; long rows no longer bind work to their original row grid.
All actual residual arithmetic uses the original residual_step JIT helper.
The queue changes only processing order, never a pruning decision.
"""
import torch
import triton as tr
import triton.language as tl
from lighthead.bounds.directed.kernels import mu
from lighthead.bounds.screening.kernels import residual_step


@tr.jit
def _plan(Count,Ends,Counter,Chunk,Bad,N:tl.constexpr,M:tl.constexpr,
          RB:tl.constexpr,POOL:tl.constexpr,CHUNK:tl.constexpr,
          ROW_BAD:tl.constexpr,ActualM=None):
    row=tl.arange(0,RB)
    active=row<M
    if ActualM is not None:active=active&(row<tl.load(ActualM))
    raw=tl.load(Count+row,active,0)
    invalid=active&((raw<0)|(raw>N))
    if ROW_BAD:
        tl.atomic_or(Bad+row,1,invalid,sem='relaxed')
    else:
        if tl.sum(invalid.to(tl.int32),0)>0:
            tl.atomic_or(Bad,1,sem='relaxed')
    count=tl.where(active,tl.maximum(0,tl.minimum(raw,N)),0)
    # Small survivor populations retain one candidate/CTA job to avoid
    # sacrificing available parallelism. Large populations amortize the
    # atomic queue and row-vector reload across several candidates.
    total=tl.sum(count,0)
    size=tl.where(total<=2*POOL,1,CHUNK)
    jobs=(count+size-1)//size
    ends=tl.cumsum(jobs,0)
    tl.store(Ends+row,ends,row<M)
    tl.store(Chunk,size)
    tl.store(Counter,POOL)


@tr.jit
def _balanced(H,A,HN,Ids,Count,Ends,Counter,Chunk,
              P0,S0,R0,P1,S1,R1,P2,S2,R2,WN,ZL,ZH,L,U,T,NextIds,NextCount,Bad,
              N:tl.constexpr,M:tl.constexpr,D:tl.constexpr,QG:tl.constexpr,
              NG:tl.constexpr,ACC:tl.constexpr,B:tl.constexpr,G:tl.constexpr,
              RB:tl.constexpr,PLANES:tl.constexpr,ROW_BAD:tl.constexpr):
    job=tl.program_id(0)
    total=tl.load(Ends+M-1)
    chunk=tl.load(Chunk)
    rows=tl.arange(0,RB)
    j=tl.arange(0,B);g=tl.arange(0,G)
    # First job is statically assigned; only additional jobs use queue atomics.
    while job<total:
        ends=tl.load(Ends+rows,rows<M,total)
        t=tl.sum(((rows<M)&(ends<=job)).to(tl.int32),0)
        # Monotone prefix and job<total guarantee t<M; guard defensively.
        if t<M:
            prev=tl.load(Ends+t-1,t>0,0)
            count=tl.maximum(0,tl.minimum(tl.load(Count+t),N))
            start=(job-prev)*chunk
            stop=tl.minimum(start+chunk,count)
            h=tl.load(H+t*D+j,j<D,0).to(tl.float32)
            a=tl.load(A+t*NG+g,g<NG,0)
            hn=tl.load(HN+t);threshold=tl.load(T+t)
            for p in range(start,stop):
                r=tl.load(Ids+t*N+p).to(tl.int64)
                if (r>=0)&(r<N):
                    idx=t*N+r;stock=mu(mu(hn,tl.load(WN+r)),ACC)
                    zl=tl.load(ZL+idx);zh=tl.load(ZH+idx)
                    l=tl.load(L+idx).to(tl.float32);u=tl.load(U+idx).to(tl.float32)
                    zl,zh,l,u,ok=residual_step(h,a,stock,j,g,r,P0,S0,R0,zl,zh,l,u,D,QG,NG,H.dtype.element_ty)
                    if ~ok:tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
                    survive=(u>=threshold)|~ok
                    if survive:
                        zl,zh,l,u,ok2=residual_step(h,a,stock,j,g,r,P1,S1,R1,zl,zh,l,u,D,QG,NG,H.dtype.element_ty)
                        ok=ok&ok2
                        if ~ok:tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
                        survive2=(u>=threshold)|~ok
                        if PLANES==3:
                            if survive2:
                                zl,zh,l,u,ok3=residual_step(h,a,stock,j,g,r,P2,S2,R2,zl,zh,l,u,D,QG,NG,H.dtype.element_ty)
                                ok=ok&ok3
                                if ~ok:tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
                        if (u>=threshold)|~ok:
                            dest=tl.atomic_add(NextCount+t,1,sem='relaxed')
                            if (dest>=0)&(dest<N):tl.store(NextIds+t*N+dest,r.to(tl.int32))
                            else:tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
                    tl.store(ZL+idx,zl);tl.store(ZH+idx,zh)
                    tl.store(L+idx,l);tl.store(U+idx,u)
                else:
                    tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
        job=tl.atomic_add(Counter,1,sem='relaxed')


def launch_balanced(head,hp,an,hn,src,ct,planes,zl,zh,lo,hi,t,dst,nc,bad,
                    *,rowwise=False,actual_m=None,config):
    """No host reads; planner overwrites queue counters on every replay."""
    m,d=hp.shape;n=head.n
    pool,chunk=config
    rb=tr.next_power_of_2(m);db=tr.next_power_of_2(d);gb=tr.next_power_of_2(head.ng)
    ends=torch.empty(m,device=hp.device,dtype=torch.int32)
    counter=torch.empty((),device=hp.device,dtype=torch.int32)
    chunk_ptr=torch.empty_like(counter)
    _plan[(1,)](ct,ends,counter,chunk_ptr,bad,n,m,rb,pool,chunk,rowwise,actual_m,num_warps=4)
    ps=[p[:3] for p in planes];np=len(ps);ps+=ps[-1:]*(3-np)
    _balanced[(pool,)](hp,an,hn,src,ct,ends,counter,chunk_ptr,
        *[z for p in ps for z in p],head.wn,zl,zh,lo,hi,t,dst,nc,bad,
        n,m,d,head.g,head.ng,head.acc,db,gb,rb,np,rowwise,
        num_warps=head.warps,enable_fp_fusion=False)
    return dict(jobs=ends[-1:],queue=counter,chunk=chunk_ptr,pool=pool)
