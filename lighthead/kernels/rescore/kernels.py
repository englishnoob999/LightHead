"""Small fused kernels. Native GEMV itself remains torch.nn.functional.linear."""
import triton as tr
import triton.language as tl

@tr.jit
def gather_rows(W,Ids,Count,Dest,D:tl.constexpr,ROWS:tl.constexpr,CAP:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0);j=tl.program_id(1)*B+tl.arange(0,B)
    count=tl.load(Count);valid=(i<count)&(count<=CAP)
    r=tl.load(Ids+i,valid,0).to(tl.int64)
    v=tl.load(W+r*D+j,valid&(j<D),0)
    tl.store(Dest+i*D+j,v,j<D)

@tr.jit
def scatter_rows(Ids,Count,Values,Out,ROWS:tl.constexpr,CAP:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);count=tl.load(Count)
    valid=(i<ROWS)&(i<count)&(count<=CAP)
    r=tl.load(Ids+i,valid,0);v=tl.load(Values+i,valid,0)
    tl.store(Out+r,v,valid)

@tr.jit
def initial_bounds(Center,QN,WN,R,A,HN,HPN,Err,Upper,Lower,N:tl.constexpr,NG:tl.constexpr,ACC:tl.constexpr,STOCK:tl.constexpr,B:tl.constexpr,G:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);g=tl.arange(0,G)
    c=tl.load(Center+i,i<N,0);qn=tl.load(QN+i,i<N,0);wn=tl.load(WN+i,i<N,0)
    a=tl.load(A+g,g<NG,0);r=tl.load(R+i[:,None]*NG+g[None,:],(i[:,None]<N)&(g[None,:]<NG),0)
    hn=tl.load(HN);hpn=tl.load(HPN)
    err=ACC*hpn*qn+tl.abs(c)*0.0009765625+5.960464477539063e-8
    err=err+1.e-6*(1.+tl.abs(c)+tl.abs(c))
    rad=tl.sum(r*a[None,:],1);stock=STOCK*hn*wn
    total=(err+rad+stock)*1.001+1.e-5*(1.+tl.abs(c))
    tl.store(Err+i,err,i<N)
    tl.store(Upper+i,(c+total).to(tl.float16).to(tl.float32),i<N)
    tl.store(Lower+i,(c-total).to(tl.float16).to(tl.float32),i<N)

@tr.jit
def compact_upper(Upper,SeedMask,T,Ids,Count,N:tl.constexpr,B:tl.constexpr):
    x=tl.program_id(0)*B+tl.arange(0,B);u=tl.load(Upper+x,x<N,0);seed=tl.load(SeedMask+x,x<N,1);t=tl.load(T)
    m=((x<N)&(~seed)&((u>=t)|(u!=u)|(tl.abs(u)==float('inf')))).to(tl.int32)
    k=tl.sum(m,0);pos=tl.cumsum(m,0)-1
    if k>0:
        base=tl.atomic_add(Count,k,sem='relaxed');tl.store(Ids+base+pos,x,m!=0)

@tr.jit
def refine_emit(H,A,Ids,Count,P,S,R,CN,Center,Err,WN,Upper,T,NextIds,NextCount,D:tl.constexpr,G:tl.constexpr,NG:tl.constexpr,BITS:tl.constexpr,MUL:tl.constexpr,ACC:tl.constexpr,STOCK:tl.constexpr,BLOCK:tl.constexpr,GB:tl.constexpr,CTA:tl.constexpr):
    # Same arithmetic as lighthead.kernels.native_layers.refine; next list is written directly, avoiding
    # a vocabulary-size scan after each plane. Input/output buffers MUST differ.
    count=tl.load(Count);x=tl.arange(0,BLOCK);g=tl.arange(0,GB);h=tl.load(H+x,x<D,0).to(tl.float32);a=tl.load(A+g,g<NG,0);hn=tl.sqrt(tl.sum(h*h,0));threshold=tl.load(T)
    for p in range(tl.program_id(0),count,CTA):
        r=tl.load(Ids+p);byte=tl.load(P+r*(D*BITS//8)+x//(8//BITS),x<D,0).to(tl.int32);code=(byte>>((x%(8//BITS))*BITS))&((1<<BITS)-1)
        sc=tl.load(S+r*(D//G)+x//G,x<D,0).to(tl.float32)*MUL;v=(2*code-((1<<BITS)-1)).to(tl.float32)*sc
        c=tl.sum(h*v,0);old=tl.load(Center+r);new=old+c;err=tl.load(Err+r)+ACC*hn*tl.load(CN+r)+1e-6*(1.+tl.abs(old)+tl.abs(c));rad=tl.sum(a*tl.load(R+r*NG+g,g<NG,0),0);stock=STOCK*hn*tl.load(WN+r);u=new+(err+rad+stock)*1.001+1e-5*(1.+tl.abs(new));u=u.to(tl.float16).to(tl.float32)
        u=tl.minimum(u,tl.load(Upper+r));good=(u==u)&(tl.abs(u)<float('inf'))
        tl.store(Center+r,new);tl.store(Err+r,err);tl.store(Upper+r,u)
        if (~good)|(u>=threshold):
            dst=tl.atomic_add(NextCount,1,sem='relaxed');tl.store(NextIds+dst,r)
