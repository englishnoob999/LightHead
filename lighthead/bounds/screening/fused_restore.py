"""Fuse exact FP32 initial-bound restoration with all three residual planes.

The outward-quantized INT8 norm screen still emits a superset of candidates.
One CTA now restores each candidate's original directed bounds in registers
and refines those intervals immediately. Seeds get their full initial bounds
and never enter the residual list. No intermediate restored candidate list or
bounds for dead candidates are written to global memory.
"""
import triton as tr
import triton.language as tl
from lighthead.bounds.directed.kernels import au,ad,mu,finite,inverse_cell
from lighthead.bounds.screening.kernels import residual_step


@tr.jit
def _restore_refine(H,A,HN,C,QN,WN,R,Seeds,InIds,InCount,
                    P0,S0,R0,P1,S1,R1,P2,S2,R2,
                    ZL,ZH,L,U,T,Initial,OutIds,OutCount,Bad,
                    N:tl.constexpr,D:tl.constexpr,QG:tl.constexpr,NG:tl.constexpr,
                    S:tl.constexpr,ACC:tl.constexpr,B:tl.constexpr,G:tl.constexpr,
                    CTA:tl.constexpr,ROW_BAD:tl.constexpr,ActualM=None):
    row=tl.program_id(1);pid=tl.program_id(0)
    active=True if ActualM is None else row<tl.load(ActualM)
    if active:
        raw=tl.load(InCount+row)
        if (raw<0)|(raw>N-S):
            tl.atomic_or(Bad+(row if ROW_BAD else 0),1,sem='relaxed')
        count=tl.maximum(0,tl.minimum(raw,N-S))
        j=tl.arange(0,B);g=tl.arange(0,G)
        h=tl.load(H+row*D+j,j<D,0).to(tl.float32)
        a=tl.load(A+row*NG+g,g<NG,0.)
        hn=tl.load(HN+row);threshold=tl.load(T+row)
        initial=tl.full((),0,tl.int32)
        for slot in range(pid,count+S,CTA):
            is_seed=slot<S
            if is_seed:
                r=tl.load(Seeds+row*S+slot).to(tl.int64)
            else:
                r=tl.load(InIds+row*N+slot-S).to(tl.int64)
            if (r>=0)&(r<N):
                idx=row*N+r
                # Keep the same outward equation and RN-even endpoint
                # conversion as the original FP32 restoration kernel.
                c=tl.load(C+idx).to(tl.float32)
                qn=tl.load(QN+r);wn=tl.load(WN+r)
                e=au(mu(mu(hn,qn),ACC),inverse_cell(c,C.dtype.element_ty))
                zl=ad(c,-e);zh=au(c,e)
                stock=mu(mu(hn,wn),ACC)
                rr=tl.load(R+r*NG+g,g<NG,0.)
                rad=tl.reduce(mu(rr,a),0,au)
                total=au(rad,stock)
                DT:tl.constexpr=tl.bfloat16 if C.dtype.element_ty==tl.bfloat16 else tl.float16
                lo=ad(zl,-total).to(DT,fp_downcast_rounding='rtne').to(tl.float32)
                hi=au(zh,total).to(DT,fp_downcast_rounding='rtne').to(tl.float32)
                ok=finite(zl)&finite(zh)&finite(lo)&finite(hi)&(lo<=hi)
                if ~ok:tl.atomic_or(Bad+(row if ROW_BAD else 0),1,sem='relaxed')
                live=is_seed
                if ~is_seed&((hi>=threshold)|~ok):
                    initial+=1
                    zl,zh,lo,hi,ok0=residual_step(h,a,stock,j,g,r,P0,S0,R0,zl,zh,lo,hi,D,QG,NG,H.dtype.element_ty)
                    ok=ok0&ok
                    if ~ok:tl.atomic_or(Bad+(row if ROW_BAD else 0),1,sem='relaxed')
                    if (hi>=threshold)|~ok:
                        zl,zh,lo,hi,ok1=residual_step(h,a,stock,j,g,r,P1,S1,R1,zl,zh,lo,hi,D,QG,NG,H.dtype.element_ty)
                        ok=ok&ok1
                        if ~ok:tl.atomic_or(Bad+(row if ROW_BAD else 0),1,sem='relaxed')
                        if (hi>=threshold)|~ok:
                            zl,zh,lo,hi,ok2=residual_step(h,a,stock,j,g,r,P2,S2,R2,zl,zh,lo,hi,D,QG,NG,H.dtype.element_ty)
                            ok=ok&ok2
                            if ~ok:tl.atomic_or(Bad+(row if ROW_BAD else 0),1,sem='relaxed')
                            if (hi>=threshold)|~ok:
                                dest=tl.atomic_add(OutCount+row,1,sem='relaxed')
                                if (dest>=0)&(dest<N-S):
                                    tl.store(OutIds+row*N+dest,r.to(tl.int32))
                                else:tl.atomic_or(Bad+(row if ROW_BAD else 0),1,sem='relaxed')
                                live=tl.full((),True,tl.int1)
                if live:
                    # Seeds and terminal survivors are the only dense
                    # slots any sparse validation/rescore path consumes.
                    tl.store(ZL+idx,zl);tl.store(ZH+idx,zh)
                    tl.store(L+idx,lo);tl.store(U+idx,hi)
            else:
                tl.atomic_or(Bad+(row if ROW_BAD else 0),1,sem='relaxed')
        if initial>0:
            base=tl.atomic_add(Initial+row,initial,sem='relaxed')
            if (base<0)|(base+initial>N-S):
                tl.atomic_or(Bad+(row if ROW_BAD else 0),1,sem='relaxed')


def restore_refine(hp,an,hn,y,qn,wn,r,seed,src,coarse_count,planes,zl,zh,lo,hi,t,
                   initial,dst,terminal,bad,acc,qg,ctas,warps,*,rowwise=False,actual_m=None):
    """Requires separate/pre-zeroed count tensors and distinct input/output IDs."""
    m,d=hp.shape;n=y.shape[1];ng=an.shape[1];s=seed.shape[1]
    if len(planes)!=3 or qg<1 or d%qg or d%8:
        raise ValueError('fused residual restoration geometry')
    ps=[v for p in planes for v in p[:3]]
    _restore_refine[(ctas,m)](hp,an,hn,y,qn,wn,r,seed,src,coarse_count,*ps,
        zl,zh,lo,hi,t,initial,dst,terminal,bad,n,d,qg,ng,s,acc,
        tr.next_power_of_2(d),tr.next_power_of_2(ng),ctas,rowwise,actual_m,
        num_warps=warps,enable_fp_fusion=False)
