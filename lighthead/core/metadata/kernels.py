"""PTX outward endpoints on old fused residual traversal; no empirical margins."""
import triton as tr
import triton.language as tl
from lighthead.bounds.directed.kernels import au,ad,mu,md,sq_up,finite,inverse_cell
from lighthead.bounds.screening.kernels import residual_step

@tr.jit
def group_norm(H,Inv,Ids,A,Bad,D:tl.constexpr,NG:tl.constexpr,W:tl.constexpr,B:tl.constexpr,ROW_BAD:tl.constexpr=False):
    t=tl.program_id(1);g=tl.program_id(0);j=tl.arange(0,B)
    i=tl.load(Ids+g*W+j,j<W,D).to(tl.int32)
    h=tl.load(H+t*D+i,i<D,0).to(tl.float32)
    v=tl.load(Inv+i,i<D,0);x=h*v # exact finite half times bounded power of two
    a=sq_up(tl.reduce(mu(x,x),0,au))
    if ~finite(a):tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
    tl.store(A+t*NG+g,a)

@tr.jit
def seed_interval(Y,Seed,HN,WN,SV,SL,SU,T,SM,Bad,N:tl.constexpr,S:tl.constexpr,CAP:tl.constexpr,K:tl.constexpr,ACC:tl.constexpr,B:tl.constexpr,KPtr=None,DYNAMIC:tl.constexpr=False,ROW_BAD:tl.constexpr=False,ROW_START:tl.constexpr=0,LAYOUT:tl.constexpr=0,PARTS:tl.constexpr=1):
    local_row=tl.program_id(0);t=ROW_START+local_row;j=tl.arange(0,B);active=j<S
    r=tl.load(Seed+t*S+j,active,0).to(tl.int64);valid=active&(r>=0)&(r<N)
    # Native is the original padded cross-query GEMM. The opt-in TP2
    # layouts use only each query's own FP16 seed scores, or FP32 partials.
    if LAYOUT==2:
        p=tl.arange(0,PARTS)
        part=tl.load(Y+(t*S+j[:,None])*PARTS+p[None,:],active[:,None],0.)
        c=tl.sum(part,1).to(tl.float16,fp_downcast_rounding='rtne').to(tl.float32)
    elif LAYOUT==1:
        c=tl.load(Y+t*S+j,active,0).to(tl.float32)
    else:
        c=tl.load(Y+t*CAP+local_row*S+j,active,0).to(tl.float32)
    DT:tl.constexpr=tl.float16 if LAYOUT==2 else Y.dtype.element_ty
    e=mu(mu(tl.load(HN+t),tl.load(WN+r,valid,0)),ACC)
    # native partial pre-round -> exact -> stock pre-round, 2 errors + inverse half cell
    rad=au(au(e,e),inverse_cell(c,DT))
    l=ad(c,-rad).to(DT,fp_downcast_rounding='rtne').to(tl.float32)
    u=au(c,rad).to(DT,fp_downcast_rounding='rtne').to(tl.float32)
    good=valid&finite(c)&finite(l)&finite(u)&(l<=u)
    sid=tl.sort(tl.where(valid,r,N).to(tl.int32));prev=tl.gather(sid,tl.maximum(j-1,0),axis=0)
    dup=(j>0)&(sid<N)&(sid==prev)
    ok=(tl.sum((active&~good).to(tl.int32),0)==0)&(tl.sum(dup.to(tl.int32),0)==0)
    ordered=tl.sort(tl.where(active&good,l,-float('inf')),descending=True)
    if DYNAMIC:
        k=tl.load(KPtr+t);ok=ok&(k>=1)&(k<=N)
        # K>S will use the full initial lower-bound order statistic below.
        kth=tl.where(k>S,float('inf'),tl.max(tl.where(j==k-1,ordered,-float('inf')),0))
    else:kth=tl.max(tl.where(j==K-1,ordered,-float('inf')),0)
    tl.store(SV+t*S+j,c,active);tl.store(SL+t*S+j,l,active);tl.store(SU+t*S+j,u,active)
    if ok:
        tl.store(T+t,kth);tl.store(SM+t*N+r,True,valid)
    else:
        tl.store(T+t,float('inf'));tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')

@tr.jit
def refine_three(H,A,HN,Ids,Count,P0,S0,R0,P1,S1,R1,P2,S2,R2,WN,ZL,ZH,L,U,T,NextIds,NextCount,MidL,MidU,MidIds,MidCount,MidL2,MidU2,MidIds2,MidCount2,Bad,N:tl.constexpr,D:tl.constexpr,QG:tl.constexpr,NG:tl.constexpr,ACC:tl.constexpr,B:tl.constexpr,G:tl.constexpr,CTA:tl.constexpr,SNAP:tl.constexpr,PLANES:tl.constexpr,ROW_BAD:tl.constexpr=False,COUNT_ONLY:tl.constexpr=False,ActualM=None,SKIP_EMPTY:tl.constexpr=False):
    t=tl.program_id(1);p0=tl.program_id(0);j=tl.arange(0,B);g=tl.arange(0,G)
    row_active=True
    if ActualM is not None:row_active=t<tl.load(ActualM)
    if row_active:
        raw=tl.load(Count+t)
        if (raw<0)|(raw>N):tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
        count=tl.maximum(0,tl.minimum(raw,N))
        work=p0<count if SKIP_EMPTY else True
        h=tl.load(H+t*D+j,(j<D)&work,0).to(tl.float32)
        a=tl.load(A+t*NG+g,(g<NG)&work,0);hn=tl.load(HN+t,work,0.);threshold=tl.load(T+t,work,0.)
        # Profile-only counters, one atomic add per CTA and stage, no dense snapshots.
        if COUNT_ONLY:
            first=tl.full((),0,tl.int32);second=tl.full((),0,tl.int32)
        # One bounded loop; second stage only for surviving row. No inter-CTA dependency.
        for p in range(p0,count,CTA):
            r=tl.load(Ids+t*N+p).to(tl.int64)
            if (r>=0)&(r<N):
                idx=t*N+r;stock=mu(mu(hn,tl.load(WN+r)),ACC)
                zl=tl.load(ZL+idx);zh=tl.load(ZH+idx);l=tl.load(L+idx).to(tl.float32);u=tl.load(U+idx).to(tl.float32)
                zl,zh,l,u,ok=residual_step(h,a,stock,j,g,r,P0,S0,R0,zl,zh,l,u,D,QG,NG,H.dtype.element_ty)
                if ~ok:tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
                survive=(u>=threshold)|~ok
                if COUNT_ONLY:first+=survive.to(tl.int32)
                if SNAP:
                    tl.store(MidL+idx,l);tl.store(MidU+idx,u)
                    if PLANES==3:
                        tl.store(MidL2+idx,l);tl.store(MidU2+idx,u)
                    if survive:
                        dest=tl.atomic_add(MidCount+t,1,sem='relaxed')
                        if (dest>=0)&(dest<N):tl.store(MidIds+t*N+dest,r.to(tl.int32))
                        else:tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
                if survive:
                    zl,zh,l,u,ok2=residual_step(h,a,stock,j,g,r,P1,S1,R1,zl,zh,l,u,D,QG,NG,H.dtype.element_ty)
                    ok=ok&ok2
                    if ~ok:tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
                    survive2=(u>=threshold)|~ok
                    if COUNT_ONLY:second+=survive2.to(tl.int32)
                    if PLANES==3:
                        if SNAP:
                            tl.store(MidL2+idx,l);tl.store(MidU2+idx,u)
                            if survive2:
                                d2=tl.atomic_add(MidCount2+t,1,sem='relaxed')
                                if (d2>=0)&(d2<N):tl.store(MidIds2+t*N+d2,r.to(tl.int32))
                                else:tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
                        if survive2:
                            zl,zh,l,u,ok3=residual_step(h,a,stock,j,g,r,P2,S2,R2,zl,zh,l,u,D,QG,NG,H.dtype.element_ty)
                            ok=ok&ok3
                            if ~ok:tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
                    if (u>=threshold)|~ok:
                        dest=tl.atomic_add(NextCount+t,1,sem='relaxed')
                        if (dest>=0)&(dest<N):tl.store(NextIds+t*N+dest,r.to(tl.int32))
                        else:tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
                tl.store(ZL+idx,zl);tl.store(ZH+idx,zh);tl.store(L+idx,l);tl.store(U+idx,u)
            else:tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
        if COUNT_ONLY:
            if first>0:tl.atomic_add(MidCount+t,first,sem='relaxed')
            if second>0:tl.atomic_add(MidCount2+t,second,sem='relaxed')

@tr.jit
def pack_union(Ids,Count,V,Mask,Keys,Values,Bad,N:tl.constexpr,R:tl.constexpr,CAP:tl.constexpr,B:tl.constexpr,ActualM=None,ROW_BAD:tl.constexpr=False,Rows=None,GROUP:tl.constexpr=-1):
    t=tl.program_id(1);j=tl.program_id(0)*B+tl.arange(0,B);count=tl.load(Count)
    row_active=True
    if ActualM is not None:row_active=t<tl.load(ActualM)
    if GROUP>=0:row_active=row_active&(tl.load(Rows+t)==GROUP)
    if row_active:
        active=(j<R)&(j<count)&(count>=0)&(count<=R)
        r=tl.load(Ids+j,active,0).to(tl.int64);valid=active&(r>=0)&(r<N)
        keep=valid&tl.load(Mask+t*N+r,valid,0).to(tl.int1)
        v=tl.load(V+t*R+j,keep,0).to(tl.float32)
        fail=(active&~valid)|(keep&~finite(v))
        if tl.sum(fail.to(tl.int32),0)>0:tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
        tl.store(Keys+t*CAP+j,tl.where(keep&~fail,r,N),j<CAP)
        tl.store(Values+t*CAP+j,tl.where(keep&~fail,v,-float('inf')),j<CAP)
    else:
        tl.store(Keys+t*CAP+j,N,j<CAP)
        tl.store(Values+t*CAP+j,-float('inf'),j<CAP)

@tr.jit
def pack_m1(Seed,SV,Ids,Count,V,Keys,Values,Bad,N:tl.constexpr,S:tl.constexpr,R:tl.constexpr,CAP:tl.constexpr,B:tl.constexpr):
    j=tl.program_id(0)*B+tl.arange(0,B);c=tl.load(Count)
    a=j<S;b=(j>=S)&(j<S+c)&(j-S<R)&(c>=0)&(c<=R)
    si=tl.load(Seed+j,a,0).to(tl.int64);sv=tl.load(SV+j,a,0)
    fi=tl.load(Ids+j-S,b,0).to(tl.int64);fv=tl.load(V+j-S,b,0).to(tl.float32)
    r=tl.where(a,si,fi);v=tl.where(a,sv,fv);valid=a|b
    fail=valid&((r<0)|(r>=N)|~finite(v))
    if (c<0)|(c+S>R)|(tl.sum(fail.to(tl.int32),0)>0):tl.atomic_or(Bad,1,sem='relaxed')
    tl.store(Keys+j,tl.where(valid&~fail,r,N),j<CAP);tl.store(Values+j,tl.where(valid&~fail,v,-float('inf')),j<CAP)
