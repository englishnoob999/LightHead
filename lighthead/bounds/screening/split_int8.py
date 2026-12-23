"""One packed low-digit correction with directed bounds."""
import triton as tr
import triton.language as tl
from lighthead.bounds.directed.kernels import au, ad, mu, md, finite, inverse_cell
from .two_stage import initial_endpoints

@tr.jit
def refine_split_int8(H,A,HN,Ids,Count,P,S,R,WN,ZL,ZH,L,U,T,NextIds,NextCount,Bad,N:tl.constexpr,D:tl.constexpr,QG:tl.constexpr,NG:tl.constexpr,BITS:tl.constexpr,ACC:tl.constexpr,B:tl.constexpr,G:tl.constexpr,CTA:tl.constexpr,ROW_BAD:tl.constexpr=False,ActualM=None):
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
                # Contiguous little-endian bitstream, including codes crossing bytes.
                bit=j*BITS
                off=bit//8
                stride=D*BITS//8
                b0=tl.load(P+r*stride+off,j<D,0).to(tl.int32)
                b1=tl.load(P+r*stride+off+1,(j<D)&((bit%8)+BITS>8)&(off+1<stride),0).to(tl.int32)
                code=((b0|(b1<<8))>>(bit%8))&((1<<BITS)-1)
                # S stores the original FP16 high scale. Divide by the power
                # of two in FP32, then multiply by the centered low digit.
                sc=tl.load(S+r*(D//QG)+j//QG,j<D,0).to(tl.float32)
                v=(code-(1<<(BITS-1))).to(tl.float32)*sc*(1.0/(1<<BITS))
                # A product h*v need not be exact: directed multiply both ways.
                dl=tl.reduce(md(h,v),0,ad);du=tl.reduce(mu(h,v),0,au)
                zl=ad(tl.load(ZL+idx),dl);zh=au(tl.load(ZH+idx),du)
                rr=tl.load(R+r*NG+g,g<NG,0);rad=tl.reduce(mu(a,rr),0,au)
                total=au(rad,mu(mu(hn,tl.load(WN+r)),ACC))
                lo=ad(zl,-total).to(H.dtype.element_ty,fp_downcast_rounding="rtne").to(tl.float32);hi=au(zh,total).to(H.dtype.element_ty,fp_downcast_rounding="rtne").to(tl.float32)
                l=tl.maximum(tl.load(L+idx).to(tl.float32),lo);u=tl.minimum(tl.load(U+idx).to(tl.float32),hi)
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
def _fused_tile(tile,t,C,QN,WN,R0,A,HN,H,P,S,R,ZL,ZH,L,U,SM,T,Initial,Ids,Count,Bad,Live,MidL,MidU,N:tl.constexpr,D:tl.constexpr,QG:tl.constexpr,NG:tl.constexpr,BITS:tl.constexpr,ACC:tl.constexpr,B:tl.constexpr,G:tl.constexpr,TILE:tl.constexpr,ROW_BAD:tl.constexpr,PRUNE:tl.constexpr,SNAP:tl.constexpr,SEED_MASK_ONLY:tl.constexpr=False,SPARSE_STORE:tl.constexpr=False,RNorm=None,ANorm=None,FACTOR:tl.constexpr=1.,SLACK:tl.constexpr=0.):
    i=tile*TILE+tl.arange(0,TILE)
    g=tl.arange(0,G);j=tl.arange(0,B);idx=t*N+i
    c=tl.load(C+idx,i<N,0).to(tl.float32)
    qn=tl.load(QN+i,i<N,0);wn=tl.load(WN+i,i<N,0)
    hn=tl.load(HN+t);a=tl.load(A+t*NG+g,g<NG,0)
    stock=mu(mu(hn,wn),ACC)
    e=au(mu(mu(hn,qn),ACC),inverse_cell(c,C.dtype.element_ty))
    zl=ad(c,-e);zh=au(c,e)
    seed=tl.load(SM+idx,i<N,1).to(tl.int1)
    threshold=tl.load(T+t)
    if SPARSE_STORE and SEED_MASK_ONLY and not SNAP:
        l,u,ok=initial_endpoints(R0,a,t,i,g,zl,zh,stock,seed,threshold,N,NG,tl.float16,
                                  RNorm,ANorm,FACTOR,SLACK)
    else:
        l,u,ok=initial_endpoints(R0,a,t,i,g,zl,zh,stock,seed,threshold,N,NG,tl.float16)
    if SNAP:
        tl.store(MidL+idx,l,i<N);tl.store(MidU+idx,u,i<N)
    if tl.sum(((i<N)&~ok).to(tl.int32),0)>0:
        tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
    keep=(i<N)&~seed&((u>=threshold)|~ok)
    nk=tl.sum(keep.to(tl.int32),0)
    if nk>0:
        base=tl.atomic_add(Initial+t,nk,sem='relaxed')
        if (base<0)|(base+nk>N):tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
    if PRUNE:
        live=(i<N)&(keep|seed)
    else:
        live=i<N
    if SEED_MASK_ONLY:
        tl.store(Live+idx,seed,i<N)
    elif PRUNE:
        tl.store(Live+idx,live,i<N)
    # With terminal-list validation, discarded nonseeds never need
    # an interval in global memory. The fused refinement still writes
    # each emitted candidate's final interval exactly as before.
    done=live&~keep
    if SPARSE_STORE and SEED_MASK_ONLY:
        done=done&seed
    tl.store(ZL+idx,zl,done);tl.store(ZH+idx,zh,done)
    tl.store(L+idx,l,done);tl.store(U+idx,u,done)
    if nk>0:
        h=tl.load(H+t*D+j,j<D,0).to(tl.float32)
        for step in range(nk):
            r=tl.min(tl.where(keep,i,2147483647),0).to(tl.int64)
            selected=i==r
            z0=tl.sum(tl.where(selected,zl,0.),0)
            z1=tl.sum(tl.where(selected,zh,0.),0)
            l0=tl.sum(tl.where(selected,l,0.),0)
            u0=tl.sum(tl.where(selected,u,0.),0)
            bit=j*BITS;off=bit//8;stride=D*BITS//8
            b0=tl.load(P+r*stride+off,j<D,0).to(tl.int32)
            b1=tl.load(P+r*stride+off+1,(j<D)&((bit%8)+BITS>8)&(off+1<stride),0).to(tl.int32)
            code=((b0|(b1<<8))>>(bit%8))&((1<<BITS)-1)
            sc=tl.load(S+r*(D//QG)+j//QG,j<D,0).to(tl.float32)
            v=(code-(1<<(BITS-1))).to(tl.float32)*sc*(1.0/(1<<BITS))
            z0=ad(z0,tl.reduce(md(h,v),0,ad));z1=au(z1,tl.reduce(mu(h,v),0,au))
            rad=tl.reduce(mu(a,tl.load(R+r*NG+g,g<NG,0)),0,au)
            bound=au(rad,mu(mu(hn,tl.load(WN+r)),ACC))
            ll=ad(z0,-bound).to(tl.float16,fp_downcast_rounding="rtne").to(tl.float32)
            uu=au(z1,bound).to(tl.float16,fp_downcast_rounding="rtne").to(tl.float32)
            l0=tl.maximum(l0,ll);u0=tl.minimum(u0,uu)
            good=finite(z0)&finite(z1)&finite(ll)&finite(uu)&(l0<=u0)
            if ~good:tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
            p=t*N+r
            tl.store(ZL+p,z0);tl.store(ZH+p,z1);tl.store(L+p,l0);tl.store(U+p,u0)
            if (u0>=threshold)|~good:
                dst=tl.atomic_add(Count+t,1,sem='relaxed')
                if (dst>=0)&(dst<N):tl.store(Ids+t*N+dst,r.to(tl.int32))
                else:tl.atomic_or(Bad+(t if ROW_BAD else 0),1,sem='relaxed')
            keep=keep&~selected


@tr.jit
def fused_split_int8(C,QN,WN,R0,A,HN,H,P,S,R,ZL,ZH,L,U,SM,T,Initial,Ids,Count,Bad,Live,MidL,MidU,N:tl.constexpr,D:tl.constexpr,QG:tl.constexpr,NG:tl.constexpr,BITS:tl.constexpr,ACC:tl.constexpr,B:tl.constexpr,G:tl.constexpr,TILE:tl.constexpr,ROW_BAD:tl.constexpr,PRUNE:tl.constexpr,SNAP:tl.constexpr,Work,PERSISTENT:tl.constexpr,ActualM=None,SEED_MASK_ONLY:tl.constexpr=False,SPARSE_STORE:tl.constexpr=False,RNorm=None,ANorm=None,FACTOR:tl.constexpr=1.,SLACK:tl.constexpr=0.):
    # Each tile belongs to exactly one CTA. Persistent mode uses a per-row
    # ticket counter; no block waits for any other block or uses a grid barrier.
    t=tl.program_id(1)
    row_active=True
    if ActualM is not None:row_active=t<tl.load(ActualM)
    if row_active:
        if PERSISTENT:
            tile=tl.atomic_add(Work+t,1,sem='relaxed')
            while tile<tl.cdiv(N,TILE):
                _fused_tile(tile,t,C,QN,WN,R0,A,HN,H,P,S,R,ZL,ZH,L,U,SM,T,Initial,Ids,Count,Bad,Live,MidL,MidU,N,D,QG,NG,BITS,ACC,B,G,TILE,ROW_BAD,PRUNE,SNAP,SEED_MASK_ONLY,SPARSE_STORE,RNorm,ANorm,FACTOR,SLACK)
                tile=tl.atomic_add(Work+t,1,sem='relaxed')
        else:
            _fused_tile(tl.program_id(0),t,C,QN,WN,R0,A,HN,H,P,S,R,ZL,ZH,L,U,SM,T,Initial,Ids,Count,Bad,Live,MidL,MidU,N,D,QG,NG,BITS,ACC,B,G,TILE,ROW_BAD,PRUNE,SNAP,SEED_MASK_ONLY,SPARSE_STORE,RNorm,ANorm,FACTOR,SLACK)
