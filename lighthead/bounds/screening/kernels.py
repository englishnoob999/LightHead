"""Batched list and two-plane fusion with outward rounding. Distinct lists; bounded loops. Numerical kernels disable FP fusion."""
import triton as tr
import triton.language as tl
from lighthead.bounds.directed.kernels import inverse_cell,au, ad, mu, md, finite

@tr.jit
def initial_emit(C,QN,WN,R,A,HN,ZL,ZH,L,U,SM,T,Ids,Count,Bad,N:tl.constexpr,NG:tl.constexpr,G:tl.constexpr,ACC:tl.constexpr,B:tl.constexpr,DIRECT:tl.constexpr,ROW_BAD:tl.constexpr=False,Live=None,PRUNE:tl.constexpr=False,STORE_CENTER:tl.constexpr=True,ActualM=None,PAD_LO:tl.constexpr=False):
    t=tl.program_id(1); i=tl.program_id(0)*B+tl.arange(0,B); g=tl.arange(0,G); p=t*N+i
    row_active=True
    if ActualM is not None:row_active=t<tl.load(ActualM)
    if row_active:
        c=tl.load(C+p,i<N,0).to(tl.float32);qn=tl.load(QN+i,i<N,0);wn=tl.load(WN+i,i<N,0)
        hn=tl.load(HN+t);a=tl.load(A+t*NG+g,g<NG,0)
        r=tl.load(R+i[:,None]*NG+g[None,:],(i[:,None]<N)&(g[None,:]<NG),0)
        # FP16 RN output inverse-cell radius <= |c|*2^-10 + 2^-25.
        e=au(mu(mu(hn,qn),ACC),inverse_cell(c,C.dtype.element_ty))
        if DIRECT:
            zl=tl.load(ZL+p,i<N,0);zh=tl.load(ZH+p,i<N,0)
        else:
            zl=ad(c,-e);zh=au(c,e)
        rad=tl.reduce(mu(r,a[None,:]),1,au);stock=mu(mu(hn,wn),ACC);total=au(rad,stock)
        DT:tl.constexpr=tl.bfloat16 if C.dtype.element_ty==tl.bfloat16 else tl.float16
        lo=ad(zl,-total).to(DT,fp_downcast_rounding="rtne").to(tl.float32);hi=au(zh,total).to(DT,fp_downcast_rounding="rtne").to(tl.float32)
        ok=finite(zl)&finite(zh)&finite(lo)&finite(hi)&(lo<=hi)
        if tl.sum(((i<N)&~ok).to(tl.int32),0)>0:tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
        # Strict initial interval is identical to directed bounds. Emit each nonseed row once.
        seed=tl.load(SM+p,i<N,1).to(tl.int1)
        keep=(i<N)&~seed&((hi>=tl.load(T+t))|~ok)
        if PRUNE:
            # A finite upper endpoint strictly below the threshold cannot survive
            # later interval intersections. Seeds and inconclusive lanes stay live.
            live=(i<N)&(keep|seed)
            tl.store(Live+p,live,i<N)
        else:
            live=i<N
        if STORE_CENTER:
            tl.store(ZL+p,zl,live);tl.store(ZH+p,zh,live)
        tl.store(L+p,lo,live);tl.store(U+p,hi,live)
        v=keep.to(tl.int32);nk=tl.sum(v,0);pos=tl.cumsum(v,0)-1
        if nk>0:
            base=tl.atomic_add(Count+t,nk,sem='relaxed');dst=base+pos
            if (base<0)|(base+nk>N):tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
            tl.store(Ids+t*N+dst,i,keep&(dst>=0)&(dst<N))
    else:
        if PAD_LO:tl.store(L+p,0.,i<N)

@tr.jit
def refine_emit(H,A,HN,Ids,Count,P,S,R,WN,ZL,ZH,L,U,T,NextIds,NextCount,Bad,N:tl.constexpr,D:tl.constexpr,QG:tl.constexpr,NG:tl.constexpr,BITS:tl.constexpr,ACC:tl.constexpr,B:tl.constexpr,G:tl.constexpr,CTA:tl.constexpr,ROW_BAD:tl.constexpr=False,ActualM=None):
    t=tl.program_id(1);p0=tl.program_id(0);j=tl.arange(0,B);g=tl.arange(0,G)
    row_active=True
    if ActualM is not None:row_active=t<tl.load(ActualM)
    if row_active:
        raw=tl.load(Count+t)
        if (raw<0)|(raw>N):tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
        count=tl.maximum(0,tl.minimum(raw,N))
        h=tl.load(H+t*D+j,j<D,0).to(tl.float32);a=tl.load(A+t*NG+g,g<NG,0);hn=tl.load(HN+t)
        # One residual stage per launch: bounded loop; no nested dynamic fusion.
        for p in range(p0,count,CTA):
            r=tl.load(Ids+t*N+p).to(tl.int64)
            if (r>=0)&(r<N):
                idx=t*N+r
                byte=tl.load(P+r*(D*BITS//8)+j//(8//BITS),j<D,0).to(tl.int32)
                code=(byte>>((j%(8//BITS))*BITS))&((1<<BITS)-1)
                sc=tl.load(S+r*(D//QG)+j//QG,j<D,0).to(tl.float32)
                v=(2*code-((1<<BITS)-1)).to(tl.float32)*sc # exact for FP16 scale and <= 3
                dl=tl.reduce(md(h,v),0,ad);du=tl.reduce(mu(h,v),0,au)
                zl=ad(tl.load(ZL+idx),dl);zh=au(tl.load(ZH+idx),du)
                rr=tl.load(R+r*NG+g,g<NG,0);rad=tl.reduce(mu(a,rr),0,au)
                total=au(rad,mu(mu(hn,tl.load(WN+r)),ACC))
                lo=ad(zl,-total).to(H.dtype.element_ty,fp_downcast_rounding="rtne").to(tl.float32);hi=au(zh,total).to(H.dtype.element_ty,fp_downcast_rounding="rtne").to(tl.float32)
                l=tl.maximum(tl.load(L+idx),lo);u=tl.minimum(tl.load(U+idx),hi)
                ok=finite(zl)&finite(zh)&finite(lo)&finite(hi)&(l<=u)
                if ~ok:tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
                tl.store(ZL+idx,zl);tl.store(ZH+idx,zh);tl.store(L+idx,l);tl.store(U+idx,u)
                # Intersected upper endpoint is nonincreasing. Only survivors
                # can enter the next plane. Out-of-range counts/IDs fail closed.
                if (u>=tl.load(T+t))|~ok:
                    dst=tl.atomic_add(NextCount+t,1,sem='relaxed')
                    if (dst>=0)&(dst<N):tl.store(NextIds+t*N+dst,r.to(tl.int32))
                    else:tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
            else:tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')

@tr.jit
def residual_step(h,a,stock,j,g,r,P,S,R,zl,zh,l,u,D:tl.constexpr,QG:tl.constexpr,NG:tl.constexpr,DT:tl.constexpr=tl.float16):
    # Exactly one sign bit times FP16 scale: product with FP16 hidden is
    # exactly representable in FP32 (<=22 significand bits, no underflow).
    byte=tl.load(P+r*(D//8)+j//8,j<D,0).to(tl.int32)
    sign=(byte>>(j%8))&1
    scale=tl.load(S+r*(D//QG)+j//QG,j<D,0).to(tl.float32)
    v=tl.where(sign!=0,scale,-scale)
    if DT == tl.bfloat16:
        dl=tl.reduce(md(h,v),0,ad);du=tl.reduce(mu(h,v),0,au)
    else:
        prod=h*v
        dl=tl.reduce(prod,0,ad);du=tl.reduce(prod,0,au)
    zl=ad(zl,dl);zh=au(zh,du)
    rr=tl.load(R+r*NG+g,g<NG,0)
    rad=tl.reduce(mu(a,rr),0,au);total=au(rad,stock)
    lo=ad(zl,-total).to(DT,fp_downcast_rounding='rtne').to(tl.float32)
    hi=au(zh,total).to(DT,fp_downcast_rounding='rtne').to(tl.float32)
    l=tl.maximum(l,lo);u=tl.minimum(u,hi)
    ok=finite(zl)&finite(zh)&finite(lo)&finite(hi)&(l<=u)
    return zl,zh,l,u,ok

@tr.jit
def refine_two(H,A,HN,Ids,Count,P0,S0,R0,P1,S1,R1,WN,ZL,ZH,L,U,T,NextIds,NextCount,MidL,MidU,MidIds,MidCount,Bad,N:tl.constexpr,D:tl.constexpr,QG:tl.constexpr,NG:tl.constexpr,ACC:tl.constexpr,B:tl.constexpr,G:tl.constexpr,CTA:tl.constexpr,SNAP:tl.constexpr):
    t=tl.program_id(1);p0=tl.program_id(0);j=tl.arange(0,B);g=tl.arange(0,G)
    raw=tl.load(Count+t)
    if (raw<0)|(raw>N):tl.atomic_or(Bad,1,sem='relaxed')
    count=tl.maximum(0,tl.minimum(raw,N))
    h=tl.load(H+t*D+j,j<D,0).to(tl.float32)
    a=tl.load(A+t*NG+g,g<NG,0);hn=tl.load(HN+t);threshold=tl.load(T+t)
    # One bounded loop; second stage only for surviving row. No inter-CTA dependency.
    for p in range(p0,count,CTA):
        r=tl.load(Ids+t*N+p).to(tl.int64)
        if (r>=0)&(r<N):
            idx=t*N+r;stock=mu(mu(hn,tl.load(WN+r)),ACC)
            zl=tl.load(ZL+idx);zh=tl.load(ZH+idx);l=tl.load(L+idx);u=tl.load(U+idx)
            zl,zh,l,u,ok=residual_step(h,a,stock,j,g,r,P0,S0,R0,zl,zh,l,u,D,QG,NG)
            if ~ok:tl.atomic_or(Bad,1,sem='relaxed')
            survive=(u>=threshold)|~ok
            if SNAP:
                tl.store(MidL+idx,l);tl.store(MidU+idx,u)
                if survive:
                    dest=tl.atomic_add(MidCount+t,1,sem='relaxed')
                    if (dest>=0)&(dest<N):tl.store(MidIds+t*N+dest,r.to(tl.int32))
                    else:tl.atomic_or(Bad,1,sem='relaxed')
            if survive:
                zl,zh,l,u,ok2=residual_step(h,a,stock,j,g,r,P1,S1,R1,zl,zh,l,u,D,QG,NG)
                ok=ok&ok2
                if ~ok:tl.atomic_or(Bad,1,sem='relaxed')
                if (u>=threshold)|~ok:
                    dest=tl.atomic_add(NextCount+t,1,sem='relaxed')
                    if (dest>=0)&(dest<N):tl.store(NextIds+t*N+dest,r.to(tl.int32))
                    else:tl.atomic_or(Bad,1,sem='relaxed')
            tl.store(ZL+idx,zl);tl.store(ZH+idx,zh);tl.store(L+idx,l);tl.store(U+idx,u)
        else:tl.atomic_or(Bad,1,sem='relaxed')

@tr.jit
def seed_tiles(C,Keys,N:tl.constexpr,K:tl.constexpr,B:tl.constexpr,NT:tl.constexpr):
    t=tl.program_id(1);j=tl.arange(0,B);tile=tl.program_id(0);i=tile*B+j
    c=tl.load(C+t*N+i,i<N,float('-inf')).to(tl.float32)
    c=tl.where(c==c,c,float('-inf'));c=tl.where(c==0,0.,c)
    b=c.to(tl.int32,bitcast=True);ordered=tl.where(b<0,(~b)^(-2147483648),b).to(tl.int64)
    key=(ordered<<32)|(0xffffffff-i.to(tl.int64))
    key=tl.where(i<N,key,-9223372036854775808)
    sorted_key=tl.sort(key,descending=True)
    tl.store(Keys+(t*NT+tile)*K+j,sorted_key,j<K)

@tr.jit
def seed_finish(Seed,SL,SU,T,SM,Bad,N:tl.constexpr,S:tl.constexpr,K:tl.constexpr,B:tl.constexpr):
    t=tl.program_id(0);j=tl.arange(0,B)
    r=tl.load(Seed+t*S+j,j<S,0).to(tl.int32);l=tl.load(SL+t*S+j,j<S,-float('inf'));u=tl.load(SU+t*S+j,j<S,0)
    valid=(r>=0)&(r<N);good=valid&finite(l)&finite(u)&(l<=u)
    # IDs unique by construction: topk of unique (value,id) keys or torch.topk.
    if tl.sum(((j<S)&~good).to(tl.int32),0)>0:tl.atomic_or(Bad,1,sem='relaxed')
    vals=tl.sort(l,descending=True);threshold=tl.sum(tl.where(j==K-1,vals,0.),0)
    tl.store(T+t,threshold);tl.store(SM+t*N+r,True,(j<S)&valid)

@tr.jit
def validate_mask(L,U,SM,T,Mask,Counts,Bad,N:tl.constexpr,B:tl.constexpr,ROW_BAD:tl.constexpr=False,PRUNED:tl.constexpr=False,ActualM=None):
    t=tl.program_id(1);i=tl.program_id(0)*B+tl.arange(0,B);valid=i<N;idx=t*N+i
    row_active=True
    if ActualM is not None:row_active=t<tl.load(ActualM)
    if row_active:
        live=valid
        if PRUNED:
            live=live&tl.load(Mask+idx,valid,False)
        l=tl.load(L+idx,live,0);u=tl.load(U+idx,live,0);s=tl.load(SM+idx,live,0).to(tl.int1);th=tl.load(T+t)
        keep=live&((u>=th)|s);tl.store(Mask+idx,keep,valid)
        if tl.sum((live&~(finite(l)&finite(u)&(l<=u))).to(tl.int32),0)>0:tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
        c=tl.sum(keep.to(tl.int32),0)
        if c>0:tl.atomic_add(Counts+t,c,sem='relaxed')

@tr.jit
def validate_meta(H,SL,SU,T,Initial,Terminal,Counts,Bad,N:tl.constexpr,D:tl.constexpr,S:tl.constexpr,BD:tl.constexpr,BS:tl.constexpr,ROW_BAD:tl.constexpr=False,ActualM=None):
    t=tl.program_id(0);j=tl.arange(0,BD);i=tl.arange(0,BS)
    row_active=True
    if ActualM is not None:row_active=t<tl.load(ActualM)
    if row_active:
        h=tl.load(H+t*D+j,j<D,0).to(tl.float32);l=tl.load(SL+t*S+i,i<S,0);u=tl.load(SU+t*S+i,i<S,0)
        a=tl.load(Initial+t);b=tl.load(Terminal+t);c=tl.load(Counts+t);th=tl.load(T+t)
        good=finite(th)&(a>=0)&(a<=N)&(b>=0)&(b<=a)&(c==b+S)
        if H.dtype.element_ty==tl.bfloat16:
            bits=tl.load(H+t*D+j,j<D,0).to(tl.int16,bitcast=True).to(tl.int32)&32767
            safe=(bits==0)|((bits>=10496)&(bits<=17280))
        else:safe=finite(h)
        nh=tl.sum(((j<D)&~safe).to(tl.int32),0);ns=tl.sum(((i<S)&~(finite(l)&finite(u)&(l<=u))).to(tl.int32),0)
        if (~good)|(nh>0)|(ns>0):tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')

@tr.jit
def sparse_store(Ids,Count,Vals,Mask,Out,Bad,N:tl.constexpr,R:tl.constexpr,CAP:tl.constexpr,B:tl.constexpr):
    t=tl.program_id(1);j=tl.program_id(0)*B+tl.arange(0,B);c=tl.load(Count)
    active=(j<R)&(j<c)&(c>=0)&(c<=R);r=tl.load(Ids+j,active,0);valid=(r>=0)&(r<N)
    keep=tl.load(Mask+t*N+r,active&valid,0).to(tl.int1);v=tl.load(Vals+t*R+j,j<R,0).to(tl.float32)
    if tl.sum((active&(~valid|(keep&~finite(v)))).to(tl.int32),0)>0:tl.atomic_or(Bad,1,sem='relaxed')
    tl.store(Out+t*CAP+j,tl.where(active&valid&keep,v,-float('inf')),j<R)

@tr.jit
def union_compact(Mask,Ids,Count,Bad,N:tl.constexpr,M:tl.constexpr,MB:tl.constexpr,CAP:tl.constexpr,B:tl.constexpr,Rows=None,GROUP:tl.constexpr=-1,ActualM=None):
    i=tl.program_id(0)*B+tl.arange(0,B);t=tl.arange(0,MB)
    active=t<M
    if ActualM is not None:active=active&(t<tl.load(ActualM))
    if GROUP>=0:
        active=active&(tl.load(Rows+t,active,-1)==GROUP)
    keep=tl.load(Mask+t[:,None]*N+i[None,:],active[:,None]&(i[None,:]<N),0).to(tl.int32)
    flag=(i<N)&(tl.max(keep,0)>0);v=flag.to(tl.int32);k=tl.sum(v,0);pos=tl.cumsum(v,0)-1
    if k>0:
        base=tl.atomic_add(Count,k,sem='relaxed');dst=base+pos
        if (base<0)|(base+k>N):tl.atomic_or(Bad,1,sem='relaxed')
        tl.store(Ids+dst,i,flag&(dst>=0)&(dst<CAP))

@tr.jit
def route_plan(Count,OK,Force,Bad,Flags,N:tl.constexpr,CAPS:tl.constexpr):
    c=tl.load(Count);good=(c>=0)&(c<=N)&tl.load(OK).to(tl.int1)&~tl.load(Force).to(tl.int1)&(tl.load(Bad)==0)
    claimed=tl.full((),False,tl.int1)
    for i in tl.static_range(len(CAPS)):
        select=good&~claimed&(c<=CAPS[i]);tl.store(Flags+i,select);claimed=claimed|select

@tr.jit
def fallback_flag(Route,Bad,Out):
    tl.store(Out,(tl.load(Route)==0)|(tl.load(Bad)!=0))


@tr.jit
def reemit_large(U,SM,T,K,Ids,Count,Bad,N:tl.constexpr,S:tl.constexpr,B:tl.constexpr,ActualM=None):
    row=tl.program_id(1);k=tl.load(K+row)
    row_active=True
    if ActualM is not None:row_active=row<tl.load(ActualM)
    if row_active&(k>S):
        i=tl.program_id(0)*B+tl.arange(0,B);p=row*N+i
        hi=tl.load(U+p,i<N,0.);seed=tl.load(SM+p,i<N,1).to(tl.int1)
        keep=(i<N)&~seed&((hi>=tl.load(T+row))|~finite(hi))
        v=keep.to(tl.int32);nk=tl.sum(v,0);pos=tl.cumsum(v,0)-1
        if nk>0:
            base=tl.atomic_add(Count+row,nk,sem='relaxed');dst=base+pos
            if (base<0)|(base+nk>N):tl.atomic_or(Bad,1,sem='relaxed')
            tl.store(Ids+row*N+dst,i,keep&(dst>=0)&(dst<N))
