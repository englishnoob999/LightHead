"""Exact rational host constants; no fitted or empirical safety factors."""
from fractions import Fraction
import math, struct

def f32_up(q):
    q=Fraction(q)
    if q<0: raise ValueError('nonnegative constant required')
    f=struct.unpack('<f',struct.pack('<f',float(q)))[0]
    if not math.isfinite(f): raise ValueError('constant overflow')
    if Fraction(f)<q:
        b=struct.unpack('<I',struct.pack('<f',f))[0]+1
        f=struct.unpack('<f',struct.pack('<I',b))[0]
    assert Fraction(f)>=q
    return f

def gamma_up(n, precision=24):
    u=Fraction(1,2**precision)
    if n<0 or n*u>=1: raise ValueError('invalid operation count')
    return f32_up(n*u/(1-n*u))

def upward_dot_allowance(g):
    """Enclose any FP32 RP nonnegative dot with g lanes, including subnormals."""
    if not 1<=g<=65536:raise ValueError('invalid group count')
    # Each finite RP operation is <= (1+2^-23)*x+2^-149.
    # One multiplication and at most g-1 additions lie on any path.
    # (1+u)^g <= 1/(1-g*u); sum at most 2g-1 absolute errors.
    factor=f32_up(1/(1-g*Fraction(1,2**23)))
    # A normal absolute constant conservatively covers subnormal errors.
    slack=f32_up(Fraction(2*g-1,2**126)*Fraction(factor))
    return factor,slack

def acc_bound(d):
    # Model: at most 2d+2 rounded FP32 operations on a product-to-output path.
    # Includes separately rounded multiplication and addition; excludes extra
    # undocumented low-precision arithmetic. This is an explicit assumption.
    if not 1<=d<=65536: raise ValueError('unsupported hidden size')
    return gamma_up(2*d+2)

# Exact finite binary16 RN-even reference, using rational comparisons only.
def half_rn_exact(q):
    q=Fraction(q);neg=q<0;q=abs(q)
    def val(i):return Fraction(struct.unpack('<e',struct.pack('<H',i))[0])
    if q>=65520:return -math.inf if neg else math.inf
    l,h=0,0x7bff
    while l<h:
        mid=(l+h+1)//2
        if val(mid)<=q:l=mid
        else:h=mid-1
    j=l
    if j<0x7bff:
        a,b=val(j),val(j+1)
        if q-a>b-q or (q-a==b-q and j%2):j+=1
    z=float(val(j));return -z if neg else z
