"""Weight-only certificate statistics. p is the activation exponent."""
import math
from fractions import Fraction
import torch
from lighthead.bounds.geometry.core import normal_diag,safe


def exponent(s):
    if str(s).lower() in ('inf','infty','infinity'):return math.inf
    p=float(Fraction(str(s)))
    if not math.isfinite(p) or not 1<=p<=32:raise ValueError('finite p must be in [1,32]')
    if 1<p<32/31:raise ValueError('dual q exceeds 32')
    return p


def dual(p):return 1. if math.isinf(p) else math.inf if p==1 else p/(p-1)


def tag(p):return 'inf' if math.isinf(p) else format(p,'.6g').replace('.','d')


def lp_diag(gamma,sigma,p):
    # Exact minimizer of the proxy ||gamma/D||_p ||sigma*D||_q,
    # before clamping; gamma and sigma are weight-only proxies.
    q=dual(p);return normal_diag((safe(gamma.abs()).log()/q-safe(sigma).log()/p).exp())


def norms(x,geo,p):
    """FP64 Lp over arbitrary groups, including unequal lengths; nonnegative inputs."""
    if p==2:return geo.norms(x.double())
    y=x.double()[:,geo.ids].abs();b=len(y);g=len(geo.sizes)
    if len(set(geo.sizes))==1:
        y=y.reshape(b,g,geo.sizes[0]);return torch.linalg.vector_norm(y,ord=p,dim=-1)
    idx=geo.index.expand(b,-1);z=torch.zeros((b,g),device=y.device,dtype=y.dtype)
    if math.isinf(p):return z.scatter_reduce_(1,idx,y,reduce='amax',include_self=True)
    if p==1:return z.scatter_add_(1,idx,y)
    # Scale each group by its max to avoid overflow/underflow in fractional powers.
    mx=z.scatter_reduce_(1,idx,y,reduce='amax',include_self=True);den=torch.where(mx>0,mx,torch.ones_like(mx));s=torch.zeros_like(mx).scatter_add_(1,idx,(y/den.gather(1,idx)).pow(p));return mx*s.pow(1/p)


def group_min(activations,tables,row_chunk):
    """Sum of per-group minima, chunked in vocabulary dimension."""
    b=len(activations[0]);n=len(tables[0]);out=torch.empty((b,n),device=tables[0].device,dtype=torch.float32)
    for st in range(0,n,row_chunk):
        sl=slice(st,min(n,st+row_chunk));v=None
        for a,t in zip(activations,tables):
            z=a[:,None,:]*t[None,sl,:]
            v=z if v is None else torch.minimum(v,z)
        out[:,sl]=v.sum(-1)
    return out
