"""Common indexed terminal projection for TP1 and TP2 direct rescore."""
import triton as tr
import triton.language as tl


@tr.jit
def terminal_dot(Weight, Terminal, row, slot, count, x, d,
                 N:tl.constexpr, D:tl.constexpr):
    key=tl.load(Terminal+row*N+slot,slot<count,-1).to(tl.int64)
    valid=(slot<count)&(key>=0)&(key<N)
    w=tl.load(Weight+key[:,None]*D+d[None,:],valid[:,None]&(d[None,:]<D),0).to(tl.float32)
    return key,valid,tl.sum(w*x[None,:],axis=1)
