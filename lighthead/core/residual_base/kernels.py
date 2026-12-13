"""Optional first-plane bulk kernel. Same algebra as lighthead.kernels.rescore.refine_emit, but
several indexed rows per CTA and a single atomic reservation per tile.
The altered reduction layout must pass the complete per-row interval audit.
"""
import triton as tr
import triton.language as tl

@tr.jit
def refine_tiled(H,A,Ids,Count,P,S,R,CN,Center,Err,WN,Upper,T,NextIds,NextCount,D:tl.constexpr,G:tl.constexpr,NG:tl.constexpr,BITS:tl.constexpr,MUL:tl.constexpr,ACC:tl.constexpr,STOCK:tl.constexpr,BLOCK:tl.constexpr,GB:tl.constexpr,CTA:tl.constexpr,ROWS:tl.constexpr):
    count=tl.load(Count)
    x=tl.arange(0,BLOCK);g=tl.arange(0,GB);rr=tl.arange(0,ROWS)
    h=tl.load(H+x,x<D,0).to(tl.float32);a=tl.load(A+g,g<NG,0)
    hn=tl.sqrt(tl.sum(h*h,0));threshold=tl.load(T)
    for p in range(tl.program_id(0)*ROWS,count,CTA*ROWS):
        pos=p+rr;valid=pos<count
        r=tl.load(Ids+pos,valid,0).to(tl.int64)
        mask=valid[:,None]&(x[None,:]<D)
        byte=tl.load(P+r[:,None]*(D*BITS//8)+x[None,:]//(8//BITS),mask,0).to(tl.int32)
        code=(byte>>((x[None,:]%(8//BITS))*BITS))&((1<<BITS)-1)
        sc=tl.load(S+r[:,None]*(D//G)+x[None,:]//G,mask,0).to(tl.float32)*MUL
        v=(2*code-((1<<BITS)-1)).to(tl.float32)*sc
        c=tl.sum(h[None,:]*v,1)
        old=tl.load(Center+r,valid,0);new=old+c
        err=tl.load(Err+r,valid,0)+ACC*hn*tl.load(CN+r,valid,0)+1e-6*(1.+tl.abs(old)+tl.abs(c))
        rad=tl.sum(a[None,:]*tl.load(R+r[:,None]*NG+g[None,:],valid[:,None]&(g[None,:]<NG),0),1)
        stock=STOCK*hn*tl.load(WN+r,valid,0)
        u=new+(err+rad+stock)*1.001+1e-5*(1.+tl.abs(new))
        u=u.to(tl.float16).to(tl.float32);u=tl.minimum(u,tl.load(Upper+r,valid,0))
        good=(u==u)&(tl.abs(u)<float('inf'))
        tl.store(Center+r,new,valid);tl.store(Err+r,err,valid);tl.store(Upper+r,u,valid)
        keep=(valid&((~good)|(u>=threshold))).to(tl.int32)
        k=tl.sum(keep,0);offset=tl.cumsum(keep,0)-1
        if k>0:
            dst=tl.atomic_add(NextCount,k,sem='relaxed');tl.store(NextIds+dst+offset,r.to(tl.int32),keep!=0)
