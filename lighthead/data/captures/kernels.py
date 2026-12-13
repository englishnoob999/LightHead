import triton as tr
import triton.language as tl

@tr.jit
def block_topk(C,Keys,N:tl.constexpr,K:tl.constexpr,B:tl.constexpr):
    j=tl.arange(0,B);i=tl.program_id(0)*B+j
    c=tl.load(C+i,i<N,float('-inf')).to(tl.float32)
    c=tl.where(c==c,c,float('-inf'))
    b=c.to(tl.int32,bitcast=True)
    ordered=tl.where(b<0,(~b)^(-2147483648),b).to(tl.int64)
    key=(ordered<<32)|(0xffffffff-i.to(tl.int64))
    # Padding is strictly smaller than any real row, even -inf.
    key=tl.where(i<N,key,-9223372036854775808)
    sorted_key=tl.sort(key,descending=True)
    tl.store(Keys+tl.program_id(0)*K+j,sorted_key,j<K)

@tr.jit
def finite_arrays(C,E,U,L,Bad,N:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);m=i<N
    c=tl.load(C+i,m,0);e=tl.load(E+i,m,0);u=tl.load(U+i,m,0);l=tl.load(L+i,m,0)
    fail=~((tl.abs(c)<float('inf'))&(tl.abs(e)<float('inf'))&(tl.abs(u)<float('inf'))&(tl.abs(l)<float('inf')))
    if tl.sum(fail.to(tl.int32),0)>0:tl.atomic_or(Bad,1,sem='relaxed')

@tr.jit
def finite_selected(Out,Seed,Ids,Count,T,Bad,N:tl.constexpr,S:tl.constexpr,CAP:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);n=tl.load(Count);t=tl.load(T)
    sv=tl.load(Seed+i,i<S,0);sm=(i<S)&(sv>=0)&(sv<N)
    fv=tl.load(Ids+i,(i<CAP)&(i<n)&(n<=CAP)&(n>=0),0);fm=(i<CAP)&(i<n)&(n<=CAP)&(n>=0)
    z=tl.load(Out+sv,sm,0);y=tl.load(Out+fv,fm&(fv>=0)&(fv<N),0)
    fail=((i<S)&(~sm|~(tl.abs(z)<float('inf'))))|(fm&((fv<0)|(fv>=N)|~(tl.abs(y)<float('inf'))))
    if (tl.sum(fail.to(tl.int32),0)>0)|(~(tl.abs(t)<float('inf')))|(n<0)|(n>CAP):tl.atomic_or(Bad,1,sem='relaxed')

@tr.jit
def guard_rows(X,W,Seed,Ids,Count,Out,Bad,D:tl.constexpr,S:tl.constexpr,CAP:tl.constexpr,B:tl.constexpr,CTA:tl.constexpr,G32:tl.constexpr,G64:tl.constexpr):
    # Conditional stock FP32 bound based on absolute product sum. FP16 products
    # are exactly representable in FP64. Inflate FP64 sum errors before RN.
    n=tl.load(Count);j=tl.arange(0,B);x=tl.load(X+j,j<D,0).to(tl.float64)
    if (n>=0)&(n<=CAP):
        for i in range(tl.program_id(0),S+n,CTA):
            if i<S:r=tl.load(Seed+i).to(tl.int64)
            else:r=tl.load(Ids+i-S).to(tl.int64)
            w=tl.load(W+r*D+j,j<D,0).to(tl.float64);p=x*w
            z=tl.sum(p,0);a=tl.sum(tl.abs(p),0)
            rad=(G32+G64)*a/(1.-G64)+1e-12*(1.+a)
            lo=(z-rad).to(tl.float32).to(tl.float16);hi=(z+rad).to(tl.float32).to(tl.float16)
            v=tl.load(Out+r).to(tl.float16)
            if (lo.to(tl.int16,bitcast=True)!=hi.to(tl.int16,bitcast=True))|(lo.to(tl.int16,bitcast=True)!=v.to(tl.int16,bitcast=True))|(~(tl.abs(v.to(tl.float32))<float('inf'))):
                tl.atomic_add(Bad,1,sem='relaxed')
