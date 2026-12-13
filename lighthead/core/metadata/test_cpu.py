"""Exact rational arithmetic checks for the new proof obligations (no GPU)."""
import math,random,unittest,struct
from fractions import Fraction as Q
from lighthead.bounds.directed.mathbound import acc_bound,half_rn_exact
from lighthead.core.variant.spec import parse_variant,PLANES
from lighthead.core.batch.spec import choose_capacity

def interval(c,e):
    c=Q(c);e=Q(e);r=2*e+abs(c)/1024+Q(1,2**25)
    return half_rn_exact(c-r),half_rn_exact(c+r)

class TestProof(unittest.TestCase):
    def test_variant(self):
        x=parse_variant('int5_residual3:fused:weighted_l3:signed')
        self.assertEqual((x[0],PLANES[x[1]],x[4],x[6],x[7]),(5,(1,1,1),'fused','weighted_l3',True))
    def test_inverse_cell(self):
        for i in range(0x7bff+1):
            c=Q(struct.unpack('<e',struct.pack('<H',i))[0]);radius=c/1024+Q(1,2**25)
            if i<0x7bff:
                hi=Q(struct.unpack('<e',struct.pack('<H',i+1))[0]);self.assertGreaterEqual(radius,(hi-c)/2)
            else:self.assertGreaterEqual(radius,65520-c)
            if i:
                lo=Q(struct.unpack('<e',struct.pack('<H',i-1))[0]);self.assertGreaterEqual(radius,(c-lo)/2)
    def test_seed_bounds(self):
        rng=random.Random(121)
        for _ in range(500):
            exact=Q(rng.randint(-1000000,1000000),4096);e=Q(rng.randint(0,10),4096)
            for a,b in [(-e,e),(e,-e),(0,0)]:
                c=half_rn_exact(exact+a);ref=half_rn_exact(exact+b);l,u=interval(c,e)
                self.assertLessEqual(l,ref);self.assertGreaterEqual(u,ref)
    def test_gamma(self):
        for d in (128,4096,65536):
            n=2*d+2;self.assertGreaterEqual(Q(acc_bound(d)),Q(n,2**24-n))
    def test_sign_products(self):
        vals=[0.,2**-24,2**-14,1.0009765625,65504.,-65504.]
        for a in vals:
            for b in vals:
                self.assertEqual(Q(struct.unpack('<f',struct.pack('<f',a*b))[0]),Q(a)*Q(b))
    def test_weighted_cs(self):
        h=[Q(1,32),Q(-7,8),Q(2),Q(1,4)];r=[Q(2),Q(1,8),Q(-1,32),Q(2,7)];d=[Q(1,16),Q(2),Q(16),Q(1,4)]
        self.assertLessEqual(sum(a*b for a,b in zip(h,r))**2,sum((a/b)**2 for a,b in zip(h,d))*sum((a*b)**2 for a,b in zip(r,d)))
    def test_monotone_and_ties(self):
        ref=[2,2,1,0];t=2;u=[4,3,3,1]
        prev={i for i,v in enumerate(u) if v>=t}
        for v in [[3,3,2,1],[2,2,1,0],[2,2,1,0]]:
            u=[min(a,b) for a,b in zip(u,v)];now={i for i,a in enumerate(u) if a>=t}
            self.assertTrue(now<=prev);self.assertTrue({i for i,a in enumerate(ref) if a>=t}<=now);prev=now
    def test_capacity(self):
        self.assertEqual(choose_capacity(513,[512,768,4096]),768);self.assertIsNone(choose_capacity(4097,[512,4096]))
if __name__=='__main__':unittest.main()
