"""Batched candidate kernels. No cross-token arithmetic in independent mode."""
import triton as tr
import triton.language as tl
from lighthead.core.variant.kernels import refine_row

@tr.jit
def initial_bounds_batch(Center,QN,WN,R,A,HN,HPN,Err,Upper,Lower,N:tl.constexpr,NG:tl.constexpr,ACC:tl.constexpr,STOCK:tl.constexpr,B:tl.constexpr,G:tl.constexpr):
    row=tl.program_id(1)
    Center+=row*N;Err+=row*N;Upper+=row*N;Lower+=row*N;A+=row*NG;HN+=row;HPN+=row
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
def compact_upper_batch(Upper,SeedMask,T,Ids,Count,N:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(1)
    Upper+=row*N;SeedMask+=row*N;T+=row;Ids+=row*N;Count+=row
    x=tl.program_id(0)*B+tl.arange(0,B);u=tl.load(Upper+x,x<N,0);seed=tl.load(SeedMask+x,x<N,1);t=tl.load(T)
    m=((x<N)&(~seed)&((u>=t)|(u!=u)|(tl.abs(u)==float('inf')))).to(tl.int32)
    k=tl.sum(m,0);pos=tl.cumsum(m,0)-1
    if k>0:
        base=tl.atomic_add(Count,k,sem='relaxed');tl.store(Ids+base+pos,x,m!=0)

@tr.jit
def refine_batch(H,A,Ids,Count,P0,S0,R0,C0,P1,S1,R1,C1,P2,S2,R2,C2,Center,Err,WN,Upper,T,NextIds,NextCount,Bad,Trace,D:tl.constexpr,G:tl.constexpr,NG:tl.constexpr,B0:tl.constexpr,B1:tl.constexpr,B2:tl.constexpr,M0:tl.constexpr,M1:tl.constexpr,M2:tl.constexpr,NPLANES:tl.constexpr,ACC:tl.constexpr,STOCK:tl.constexpr,BLOCK:tl.constexpr,GB:tl.constexpr,CTA:tl.constexpr,TRACE:tl.constexpr,N:tl.constexpr):
    row=tl.program_id(1)
    H+=row*D;A+=row*NG;Ids+=row*N;Count+=row;Center+=row*N;Err+=row*N;Upper+=row*N;T+=row;NextIds+=row*N;NextCount+=row
    if TRACE:Trace+=row*N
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

def launch_batch(h,an,ids,count,planes,center,err,wn,upper,t,out,nc,bad,trace,d,g,ng,ctas,warps,trace_enabled=False):
    from lighthead.data.geometry_io.bounds import gamma
    if len(planes) not in (2,3):raise ValueError('fused segment needs 2 or 3 planes')
    ps=list(planes);ps+=ps[-1:]*(3-len(ps))
    refine_batch[(ctas,h.shape[0])](h,an,ids,count,*[z for p in ps for z in p[:4]],center,err,wn,upper,t,out,nc,bad,trace,d,g,ng,*[p[4] for p in ps],*[p[5] for p in ps],len(planes),gamma(d+2*d//g+16),gamma(d+2),tr.next_power_of_2(d),tr.next_power_of_2(ng),ctas,trace_enabled,center.shape[1],num_warps=warps)

@tr.jit
def finite_arrays(C,E,U,L,Bad,N:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);m=i<N
    c=tl.load(C+i,m,0);e=tl.load(E+i,m,0);u=tl.load(U+i,m,0);l=tl.load(L+i,m,0)
    fail=~((tl.abs(c)<float('inf'))&(tl.abs(e)<float('inf'))&(tl.abs(u)<float('inf'))&(tl.abs(l)<float('inf')))
    if tl.sum(fail.to(tl.int32),0)>0:tl.atomic_or(Bad,1,sem='relaxed')


@tr.jit
def seed_gather(W,Ids,Dest,N:tl.constexpr,D:tl.constexpr,S:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0);j=tl.arange(0,B)
    r=tl.load(Ids+i,i<S,0).to(tl.int64)
    v=tl.load(W+r*D+j,(i<S)&(r>=0)&(r<N)&(j<D),0)
    tl.store(Dest+i*D+j,v,j<D)

@tr.jit
def compact_bool_batch(Mask,Ids,Count,N:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(1);i=tl.program_id(0)*B+tl.arange(0,B)
    v=tl.load(Mask+row*N+i,i<N,0).to(tl.int32);k=tl.sum(v,0);pos=tl.cumsum(v,0)-1
    if k>0:
        base=tl.atomic_add(Count+row,k,sem='relaxed');tl.store(Ids+row*N+base+pos,i,(i<N)&(v!=0)&(base+pos<N))

@tr.jit
def shared_plane(P,S,R,CN,r,x,g,h,a,hn,stock,old,err,u,active,D:tl.constexpr,G:tl.constexpr,NG:tl.constexpr,BITS:tl.constexpr,MUL:tl.constexpr,ACC:tl.constexpr):
    # Each residual code/scale and bound norm is loaded once per row per CTA.
    byte=tl.load(P+r*(D*BITS//8)+x//(8//BITS),x<D,0).to(tl.int32)
    code=(byte>>((x%(8//BITS))*BITS))&((1<<BITS)-1)
    sc=tl.load(S+r*(D//G)+x//G,x<D,0).to(tl.float32)*MUL
    v=(2*code-((1<<BITS)-1)).to(tl.float32)*sc
    c=tl.sum(h*v[None,:],1);new=old+c
    er=err+ACC*hn*tl.load(CN+r)+1e-6*(1.+tl.abs(old)+tl.abs(c))
    rr=tl.load(R+r*NG+g,g<NG,0)
    rad=tl.sum(a*rr[None,:],1)
    hi=(new+(er+rad+stock)*1.001+1e-5*(1.+tl.abs(new))).to(tl.float16).to(tl.float32)
    finite=(tl.abs(new)<float('inf'))&(tl.abs(er)<float('inf'))&(tl.abs(hi)<float('inf'))&(tl.abs(u)<float('inf'))
    return tl.where(active,new,old),tl.where(active,er,err),tl.where(active,tl.minimum(hi,u),u),(~active)|finite

@tr.jit
def refine_shared(H,A,Ids,Count,Active,P0,S0,R0,C0,P1,S1,R1,C1,P2,S2,R2,C2,Center,Err,WN,Upper,T,Bad,N:tl.constexpr,D:tl.constexpr,G:tl.constexpr,NG:tl.constexpr,TM:tl.constexpr,B0:tl.constexpr,B1:tl.constexpr,B2:tl.constexpr,M0:tl.constexpr,M1:tl.constexpr,M2:tl.constexpr,NPLANES:tl.constexpr,ACC:tl.constexpr,STOCK:tl.constexpr,BLOCK:tl.constexpr,GB:tl.constexpr,CTA:tl.constexpr):
    group=tl.program_id(1);tok=group*TM+tl.arange(0,TM);x=tl.arange(0,BLOCK);g=tl.arange(0,GB)
    raw=tl.load(Count+group)
    if (raw<0)|(raw>N):tl.atomic_or(Bad,1,sem='relaxed')
    count=tl.maximum(0,tl.minimum(raw,N))
    h=tl.load(H+tok[:,None]*D+x[None,:],x[None,:]<D,0).to(tl.float32)
    a=tl.load(A+tok[:,None]*NG+g[None,:],g[None,:]<NG,0)
    hn=tl.sqrt(tl.sum(h*h,1));threshold=tl.load(T+tok)
    for p in range(tl.program_id(0),count,CTA):
        r=tl.load(Ids+group*N+p).to(tl.int64)
        if (r>=0)&(r<N):
            j=tok*N+r;active=tl.load(Active+j).to(tl.int1)
            old=tl.load(Center+j);err=tl.load(Err+j);u=tl.load(Upper+j);stock=STOCK*hn*tl.load(WN+r)
            old,err,u,finite=shared_plane(P0,S0,R0,C0,r,x,g,h,a,hn,stock,old,err,u,active,D,G,NG,B0,M0,ACC)
            keep=active&((~finite)|(u>=threshold))
            if NPLANES>=2:
                if tl.sum(keep.to(tl.int32),0)>0:
                    old,err,u,ok=shared_plane(P1,S1,R1,C1,r,x,g,h,a,hn,stock,old,err,u,keep,D,G,NG,B1,M1,ACC)
                    finite=finite&ok;keep=keep&((~finite)|(u>=threshold))
            if NPLANES>=3:
                if tl.sum(keep.to(tl.int32),0)>0:
                    old,err,u,ok=shared_plane(P2,S2,R2,C2,r,x,g,h,a,hn,stock,old,err,u,keep,D,G,NG,B2,M2,ACC)
                    finite=finite&ok
            tl.store(Center+j,old,active);tl.store(Err+j,err,active);tl.store(Upper+j,u,active)
            if tl.sum((active&~finite).to(tl.int32),0)>0:tl.atomic_or(Bad,1,sem='relaxed')
        else:tl.atomic_or(Bad,1,sem='relaxed')

def launch_shared(h,an,ids,count,active,planes,center,err,wn,upper,t,bad,d,g,ng,ctas,warps,group):
    from lighthead.data.geometry_io.bounds import gamma
    if len(planes) not in (2,3) or group not in (2,4) or h.shape[0]%group:raise ValueError('unsupported shared residual shape')
    ps=list(planes);ps+=ps[-1:]*(3-len(ps))
    refine_shared[(ctas,h.shape[0]//group)](h,an,ids,count,active,*[z for p in ps for z in p[:4]],center,err,wn,upper,t,bad,center.shape[1],d,g,ng,group,*[p[4] for p in ps],*[p[5] for p in ps],len(planes),gamma(d+2*d//g+16),gamma(d+2),tr.next_power_of_2(d),tr.next_power_of_2(ng),ctas,num_warps=warps)
