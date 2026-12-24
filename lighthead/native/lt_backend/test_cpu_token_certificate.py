"""Real-arithmetic sanity checks for the sufficient interval token condition.

These tests exercise set/prefix reasoning; CUDA tests independently check the
actual directed-rounding / upstream native filter and RNG implementation.
"""
import itertools
import math
import random
import unittest


def cert(lo,hi,noise,k,p):
    kth_lo=sorted(lo,reverse=True)[k-1]
    kth_hi=sorted(hi,reverse=True)[k-1]
    possible=[i for i in range(len(lo)) if hi[i]>=kth_lo]
    w=max(possible,key=lambda i:lo[i]+noise[i])
    if any(hi[i]+noise[i]>=lo[w]+noise[w] for i in possible if i!=w):
        return None
    contenders=sum(hi[i]>=lo[w] for i in range(len(lo)) if i!=w)
    if contenders>=k:return None
    if p==1 or contenders==0:return w
    certain=[i for i in possible if lo[i]>kth_hi or len(lo)==k]
    prefix=set(i for i in certain if hi[i]<lo[w])|{w}
    top_hi=max(hi);top_lo=max(lo)
    lower=sum(math.exp(min(lo[i]-top_hi,0.)) for i in prefix)
    upper=sum(math.exp(min(hi[i]-top_lo,0.)) for i in possible)
    return w if lower>(1-p)*upper else None


def outcomes(z,noise,k,p):
    # Exercise ALL legal top-k tie subsets, including retaining every tie.
    kth=sorted(z,reverse=True)[k-1]
    above=[i for i,x in enumerate(z) if x>kth]
    tied=[i for i,x in enumerate(z) if x==kth]
    for n in range(k-len(above),len(tied)+1):
        for subset in itertools.combinations(tied,n):
            support=above+list(subset)
            # Enumerate ascending ties as arbitrary ordering.
            for order in itertools.permutations(support):
                if any(z[a]>z[b] for a,b in zip(order,order[1:])):continue
                weight=[math.exp(z[i]-max(z)) for i in order]
                total=sum(weight);cum=0;kept=[]
                for j,i in enumerate(order):
                    cum+=weight[j]
                    if cum>(1-p)*total or j==len(order)-1:kept.append(i)
                best=max(z[i]+noise[i] for i in kept)
                yield {i for i in kept if z[i]+noise[i]==best}


class TokenCertificateCPU(unittest.TestCase):
    def test_exhaustive_intervals_ties_and_nucleus(self):
        rng=random.Random(917)
        covered=nucleus=0
        for _ in range(300):
            lo=[rng.randrange(-6,7)/2 for _ in range(4)]
            hi=[a+rng.randrange(0,4)/4 for a in lo]
            noise=[rng.randrange(-12,13)/4 for _ in lo]
            k=rng.randrange(1,len(lo)+1);p=rng.choice((.4,.6,.8,.95,1.))
            w=cert(lo,hi,noise,k,p)
            if w is None:continue
            covered+=1
            if p<1 and any(hi[i]>=lo[w] for i in range(len(lo)) if i!=w):nucleus+=1
            for z in itertools.product(*[(a,(a+b)/2,b) for a,b in zip(lo,hi)]):
                for winners in outcomes(z,noise,k,p):
                    self.assertEqual(winners,{w},(lo,hi,noise,k,p,z))
        self.assertGreater(covered,60)
        self.assertGreater(nucleus,0)

    def test_wide_but_separated(self):
        self.assertEqual(cert([10.,1.,0.],[10.5,1.5,.5],[0.,0.,0.],2,.95),0)
        self.assertIsNone(cert([-1.,-1.],[1.,1.],[0.,0.],1,1.))


if __name__=='__main__':unittest.main()
