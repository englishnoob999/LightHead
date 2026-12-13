"""Graph-compatible row compaction and persistent indexed GEMV (M=1).
All launches have static grid sizes. Only active IDs read residual/FP16 payload.
Conditional FP32 model, no bit-exact native sampler claim.
"""
import triton as tr
import triton.language as tl

@tr.jit
def compact(Mask,Ids,Count,N:tl.constexpr,B:tl.constexpr):
    x=tl.program_id(0)*B+tl.arange(0,B);m=tl.load(Mask+x,x<N,0).to(tl.int32)
    k=tl.sum(m,0);pos=tl.cumsum(m,0)-1
    if k>0:
        base=tl.atomic_add(Count,k,sem='relaxed');tl.store(Ids+base+pos,x,(x<N)&(m!=0))

@tr.jit
def refine(H,A,Ids,Count,P,S,R,CN,Center,Err,WN,Mask,Upper,T, N:tl.constexpr,D:tl.constexpr,G:tl.constexpr,NG:tl.constexpr,BITS:tl.constexpr,MUL:tl.constexpr,ACC:tl.constexpr,STOCK:tl.constexpr,BLOCK:tl.constexpr,GB:tl.constexpr,CTA:tl.constexpr):
    count=tl.load(Count);x=tl.arange(0,BLOCK);g=tl.arange(0,GB);h=tl.load(H+x,x<D,0).to(tl.float32);a=tl.load(A+g,g<NG,0);hn=tl.sqrt(tl.sum(h*h,0));threshold=tl.load(T)
    for p in range(tl.program_id(0),count,CTA):
        r=tl.load(Ids+p);byte=tl.load(P+r*(D*BITS//8)+x//(8//BITS),x<D,0).to(tl.int32);code=(byte>>((x%(8//BITS))*BITS))&((1<<BITS)-1)
        sc=tl.load(S+r*(D//G)+x//G,x<D,0).to(tl.float32)*MUL;v=(2*code-((1<<BITS)-1)).to(tl.float32)*sc
        c=tl.sum(h*v,0);old=tl.load(Center+r);new=old+c;err=tl.load(Err+r)+ACC*hn*tl.load(CN+r)+1e-6*(1.+tl.abs(old)+tl.abs(c));rad=tl.sum(a*tl.load(R+r*NG+g,g<NG,0),0);stock=STOCK*hn*tl.load(WN+r);u=new+(err+rad+stock)*1.001+1e-5*(1.+tl.abs(new));u=u.to(tl.float16).to(tl.float32)
        # Monotone intersection of two valid uppers. Nonfinite => do not prune.
        u=tl.minimum(u,tl.load(Upper+r));good=(u==u)&(tl.abs(u)<float('inf'))
        tl.store(Center+r,new);tl.store(Err+r,err);tl.store(Upper+r,u);tl.store(Mask+r,(~good)|(u>=threshold))

@tr.jit
def final_dot(H,W,Ids,Count,Out,D:tl.constexpr,BLOCK:tl.constexpr,CAP:tl.constexpr,CTA:tl.constexpr):
    raw_count=tl.load(Count);count=tl.where(raw_count<=CAP,raw_count,0);x=tl.arange(0,BLOCK);h=tl.load(H+x,x<D,0).to(tl.float32)
    for p in range(tl.program_id(0),count,CTA):
        r=tl.load(Ids+p);w=tl.load(W+r*D+x,x<D,0).to(tl.float32);y=tl.sum(h*w,0);tl.store(Out+r,y.to(tl.float16))
