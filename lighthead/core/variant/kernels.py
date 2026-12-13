"""Register-resident per-row residual fusion. No inter-plane candidate lists.
The arithmetic matches the residual refinement refine_emit model; the compiled reduction/FMA
order is not asserted identical. Invalid intermediates force stock fallback.
"""
import triton as tr
import triton.language as tl

@tr.jit
def refine_row(P,S,R,CN,r,x,g,h,a,hn,stock,old,err,u,D:tl.constexpr,G:tl.constexpr,NG:tl.constexpr,BITS:tl.constexpr,MUL:tl.constexpr,ACC:tl.constexpr):
    byte=tl.load(P+r*(D*BITS//8)+x//(8//BITS),x<D,0).to(tl.int32)
    code=(byte>>((x%(8//BITS))*BITS))&((1<<BITS)-1)
    sc=tl.load(S+r*(D//G)+x//G,x<D,0).to(tl.float32)*MUL
    v=(2*code-((1<<BITS)-1)).to(tl.float32)*sc
    c=tl.sum(h*v,0)
    new=old+c
    er=err+ACC*hn*tl.load(CN+r)+1e-6*(1.+tl.abs(old)+tl.abs(c))
    rad=tl.sum(a*tl.load(R+r*NG+g,g<NG,0),0)
    hi=new+(er+rad+stock)*1.001+1e-5*(1.+tl.abs(new))
    hi=hi.to(tl.float16).to(tl.float32)
    # Flag invalid intermediates even if min would hide a NaN.
    finite=(tl.abs(new)<float('inf'))&(tl.abs(er)<float('inf'))&(tl.abs(hi)<float('inf'))&(tl.abs(u)<float('inf'))
    hi=tl.minimum(hi,u)
    return new,er,hi,finite

@tr.jit
def refine_fused(H,A,Ids,Count,P0,S0,R0,C0,P1,S1,R1,C1,P2,S2,R2,C2,Center,Err,WN,Upper,T,NextIds,NextCount,Bad,Trace,D:tl.constexpr,G:tl.constexpr,NG:tl.constexpr,B0:tl.constexpr,B1:tl.constexpr,B2:tl.constexpr,M0:tl.constexpr,M1:tl.constexpr,M2:tl.constexpr,NPLANES:tl.constexpr,ACC:tl.constexpr,STOCK:tl.constexpr,BLOCK:tl.constexpr,GB:tl.constexpr,CTA:tl.constexpr,TRACE:tl.constexpr,N:tl.constexpr):
    raw_count=tl.load(Count)
    if (raw_count<0)|(raw_count>N):tl.atomic_or(Bad,1,sem='relaxed')
    count=tl.maximum(0,tl.minimum(raw_count,N))
    x=tl.arange(0,BLOCK);g=tl.arange(0,GB)
    h=tl.load(H+x,x<D,0).to(tl.float32);a=tl.load(A+g,g<NG,0)
    hn=tl.sqrt(tl.sum(h*h,0));threshold=tl.load(T)
    for p in range(tl.program_id(0),count,CTA):
        r=tl.load(Ids+p).to(tl.int64)
        if (r>=0)&(r<N):
            old=tl.load(Center+r);err=tl.load(Err+r);u=tl.load(Upper+r)
            stock=STOCK*hn*tl.load(WN+r)
            old,err,u,finite=refine_row(P0,S0,R0,C0,r,x,g,h,a,hn,stock,old,err,u,D,G,NG,B0,M0,ACC)
            depth=tl.full((),1,tl.int32)
            keep=(~finite)|(u>=threshold)
            if NPLANES>=2:
                if keep:
                    old,err,u,ok=refine_row(P1,S1,R1,C1,r,x,g,h,a,hn,stock,old,err,u,D,G,NG,B1,M1,ACC)
                    finite=finite&ok;keep=(~finite)|(u>=threshold);depth=2
            if NPLANES>=3:
                if keep:
                    old,err,u,ok=refine_row(P2,S2,R2,C2,r,x,g,h,a,hn,stock,old,err,u,D,G,NG,B2,M2,ACC)
                    finite=finite&ok;keep=(~finite)|(u>=threshold);depth=3
            tl.store(Center+r,old);tl.store(Err+r,err);tl.store(Upper+r,u)
            if ~finite:tl.atomic_or(Bad,1,sem='relaxed')
            if TRACE:
                # For the input list only. Positive = survived the segment;
                # negative = removed at this depth. No reset required: every
                # current source row is overwritten, other rows never read.
                tl.store(Trace+r,tl.where(keep,depth,-depth))
            if keep:
                dst=tl.atomic_add(NextCount,1,sem='relaxed')
                if (dst>=0)&(dst<N):tl.store(NextIds+dst,r.to(tl.int32))
                else:tl.atomic_or(Bad,1,sem='relaxed')
        else:tl.atomic_or(Bad,1,sem='relaxed')

def launch(h,an,ids,count,planes,center,err,wn,upper,t,out,nc,bad,trace,d,g,ng,ctas,warps,trace_enabled=False):
    from lighthead.data.geometry_io.bounds import gamma
    if len(planes) not in (2,3):raise ValueError('fused segment needs 2 or 3 planes')
    ps=list(planes);ps+=ps[-1:]*(3-len(ps))
    refine_fused[(ctas,)](h,an,ids,count,*[z for p in ps for z in p[:4]],center,err,wn,upper,t,out,nc,bad,trace,d,g,ng,*[p[4] for p in ps],*[p[5] for p in ps],len(planes),gamma(d+2*d//g+16),gamma(d+2),tr.next_power_of_2(d),tr.next_power_of_2(ng),ctas,trace_enabled,center.numel(),num_warps=warps)

@tr.jit
def guarded_gather(W,Ids,Count,Dest,Bad,N:tl.constexpr,D:tl.constexpr,R:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0);j=tl.arange(0,B)
    c=tl.load(Count);active=(i<c)&(c>=0)&(c<=R)
    r=tl.load(Ids+i,active,0).to(tl.int64)
    ok=(r>=0)&(r<N)
    if active&~ok:tl.atomic_or(Bad,1,sem='relaxed')
    v=tl.load(W+r*D+j,active&ok&(j<D),0)
    tl.store(Dest+i*D+j,v,j<D)
