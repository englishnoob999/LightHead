"""CPU exhaustive checks of the rank/prefix envelope (real arithmetic)."""
import itertools
import math
import random
import unittest


def envelope(lo,hi,noise,s,k,p):
    # Independent scalar specification of initial_fast.py.
    ranked=sorted(lo[:s],reverse=True)
    cutoff=ranked[k-1]
    possible=[i for i in range(len(lo)) if hi[i]>=cutoff]
    winner=max((i for i in possible if i<s),key=lambda i:lo[i]+noise[i])
    if any(hi[i]+noise[i]>=lo[winner]+noise[winner] for i in possible if i!=winner):
        return None
    suffix=[i for i in possible if i!=winner and hi[i]>=lo[winner]]
    r=len(suffix)
    if r>=k:return None
    if r==0 or p==1:return winner
    top_lo=max(lo[:s]);top_hi=max(hi[i] for i in possible)
    pl=math.exp(lo[winner]-top_hi)+sum(math.exp(ranked[i]-top_hi) for i in range(r+1,k))
    sh=sum(math.exp(min(hi[i]-top_lo,0)) for i in suffix)
    if pl>(pl+sh)*(1-p):return winner
    return None


def stock(z,noise,k,p):
    cutoff=sorted(z,reverse=True)[k-1]
    ids=sorted((i for i in range(len(z)) if z[i]>=cutoff),key=lambda i:(z[i],i))
    ex=[math.exp(z[i]-max(z)) for i in ids]
    d=sum(ex);cum=0.;kept=[]
    for j,i in enumerate(ids):
        cum+=ex[j]
        if cum/d>1-p or j==len(ids)-1:kept.append(i)
    return max(kept,key=lambda i:z[i]+noise[i])


class InitialFastMath(unittest.TestCase):
    def test_exhaustive_interval_corners(self):
        rng=random.Random(127)
        proven=nonhighest=0
        for _ in range(600):
            n,s=7,4
            # Include exact ties, wide intervals, near-equal logits, and
            # nonseed values that may displace the original seed ranking.
            lo=[rng.randrange(-4,5)/2 for i in range(n)]
            hi=[v+rng.choice((0.,.02,.25,1.)) for v in lo]
            noise=[rng.uniform(-2.,2.) for i in range(n)]
            k=rng.randint(1,s);p=rng.choice((.3,.6,.8,.95,1.))
            win=envelope(lo,hi,noise,s,k,p)
            if win is None:continue
            proven+=1
            nonhighest+=any(hi[i]>=lo[win] for i in range(n) if i!=win)
            for bits in itertools.product((0,1),repeat=n):
                z=[hi[i] if bits[i] else lo[i] for i in range(n)]
                self.assertEqual(win,stock(z,noise,k,p))
            # The envelope is also valid at interior points.
            for j in range(5):
                z=[rng.uniform(l,u) for l,u in zip(lo,hi)]
                self.assertEqual(win,stock(z,noise,k,p))
        self.assertGreater(proven,30)
        self.assertGreater(nonhighest,5)

    def test_tiled_upward_mass_is_conservative(self):
        from decimal import Decimal, localcontext
        rng=random.Random(918)
        def up(values):
            v=0.
            for x in values:
                v=math.nextafter(v+x,math.inf)
            return v
        with localcontext() as ctx:
            ctx.prec=100
            for size in (127,128,129,1024,4096):
                values=[math.ldexp(rng.random(),rng.randrange(-120,1)) for _ in range(size)]
                exact=sum(map(Decimal.from_float,values))
                for tile in (128,256,512):
                    partials=[up(values[i:i+tile]) for i in range(0,size,tile)]
                    self.assertGreaterEqual(Decimal.from_float(up(partials)),exact)

    def test_cutoff_ties_and_dangerous_suffix(self):
        self.assertIsNone(envelope([1,1,0],[1,1,0],[2,0,0],2,1,.95))
        self.assertIsNone(envelope([0,2,1],[0,2,1],[8,0,0],3,3,.1))
        self.assertEqual(envelope([0,2,1],[0,2,1],[8,0,0],3,3,.95),0)


if __name__=='__main__':unittest.main()
