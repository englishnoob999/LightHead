import triton as tr

import triton.language as tl

@tr.jit
def fmms_tile(X,W,SEED,VAL,IDS,N:tl.constexpr,D:tl.constexpr,M:tl.constexpr,TILES:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,TEMP:tl.constexpr,GREEDY:tl.constexpr,ROUND_HALF:tl.constexpr):
    t=tl.program_id(0);j=t*BN+tl.arange(0,BN);m=tl.arange(0,16);k=tl.arange(0,BK)
    a=tl.zeros((16,BN),tl.float32)
    for z in range((D+BK-1)//BK):
        kk=z*BK+k
        xx=tl.load(X+m[:,None]*D+kk[None,:],(m[:,None]<M)&(kk[None,:]<D),0)
        ww=tl.load(W+j[None,:]*D+kk[:,None],(j[None,:]<N)&(kk[:,None]<D),0)
        a=tl.dot(xx,ww,a)
    if ROUND_HALF:a=a.to(tl.float16,fp_downcast_rounding='rtne').to(tl.float32)
    if not GREEDY:
        # Independent Ada port; counter-based noise, not upstream RNG bit-compatible.
        u=tl.rand(tl.load(SEED).to(tl.uint32),(m[:,None]*N+j[None,:]).to(tl.uint32))
        u=tl.maximum(u,5.960464477539063e-8)
        a=a/TEMP-tl.log(-tl.log(u))
    a=tl.where(j[None,:]<N,a,-float('inf'))
    v=tl.max(a,1);idx=tl.argmax(a,1,tie_break_left=True)+t*BN
    tl.store(VAL+m*TILES+t,v,m<M);tl.store(IDS+m*TILES+t,idx,m<M)


