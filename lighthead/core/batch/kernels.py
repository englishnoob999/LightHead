import triton as tr
import triton.language as tl

@tr.jit
def compact_mask(Mask,Ids,Count,N:tl.constexpr,CAP:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    m=(i<N)&tl.load(Mask+i,i<N,0).to(tl.int1)
    v=m.to(tl.int32);k=tl.sum(v,0);pos=tl.cumsum(v,0)-1
    if k>0:
        base=tl.atomic_add(Count,k,sem='relaxed');j=base+pos
        tl.store(Ids+j,i,m&(j<CAP)&(j>=0))

@tr.jit
def scatter_selected(Ids,Count,Values,Mask,Out,Bad,N:tl.constexpr,R:tl.constexpr,M:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(1);j=tl.program_id(0)*B+tl.arange(0,B)
    count=tl.load(Count);valid=(j<R)&(j<count)&(count>=0)&(count<=R)
    r=tl.load(Ids+j,valid,0);ok=(r>=0)&(r<N)
    keep=tl.load(Mask+row*N+r,valid&ok,0).to(tl.int1)
    y=tl.load(Values+row*R+j,j<R,0)
    fail=valid&(~ok|(keep&~(tl.abs(y)<float('inf'))))
    if tl.sum(fail.to(tl.int32),0)>0:tl.atomic_or(Bad,1,sem='relaxed')
    tl.store(Out+row*N+r,y,valid&ok&keep)
