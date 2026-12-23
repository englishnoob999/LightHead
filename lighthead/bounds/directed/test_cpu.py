import unittest,struct,random,math
from fractions import Fraction as F
from .mathbound import f32_up,gamma_up,acc_bound,half_rn_exact,upward_dot_allowance

def rn32(x):return struct.unpack('<f',struct.pack('<f',float(x)))[0]
def rn16(x):return struct.unpack('<e',struct.pack('<e',float(x)))[0]
def up(x):return f32_up(x) if x>=0 else -down(-x)
def down(x):
    if x<0:return -up(-x)
    z=rn32(x)
    if F(z)>x:z=struct.unpack('<f',struct.pack('<I',struct.unpack('<I',struct.pack('<f',z))[0]-1))[0]
    return z

def dot_interval(x,y):
    l=u=0.
    for a,b in zip(x,y):
        p=F(a)*F(b);l=down(F(l)+F(down(p)));u=up(F(u)+F(up(p)))
    return F(l),F(u)
class Test(unittest.TestCase):
    def test_gamma(self):
        for d in [1,128,4096,8192,65536]:
            t=2*d+2;q=F(t,2**24-t);self.assertGreaterEqual(F(acc_bound(d)),q)
    def test_upward_dot_allowance(self):
        rng=random.Random(2319)
        for g in (1,2,4,16,64,128):
            factor,slack=map(F,upward_dot_allowance(g))
            self.assertGreaterEqual(factor,(1+F(1,2**23))**g)
            self.assertGreaterEqual(slack,F(2*g-1,2**149)*factor)
            vectors=[([2.**-80]*g,[2.**-80]*g),
                     ([1.]*g,[1.]*g)]
            for _ in range(15):
                x=[rn32(rng.random()*2.**rng.randrange(-80,20)) for _ in range(g)]
                y=[rn32(rng.random()*2.**rng.randrange(-80,20)) for _ in range(g)]
                vectors.append((x,y))
            for x,y in vectors:
                total=F(0)
                for a,b in zip(x,y):
                    total=F(f32_up(total+F(f32_up(F(a)*F(b)))))
                # Compare squared rational quantities instead of introducing
                # an approximate sqrt in the proof test.
                remaining=max(F(0),total-slack)
                norm_x=sum(F(v)**2 for v in x)
                norm_y=sum(F(v)**2 for v in y)
                self.assertLessEqual(remaining**2,factor**2*norm_x*norm_y)

    def test_gamma64(self):self.assertGreaterEqual(F(gamma_up(8194,53)),F(8194,2**53-8194))
    def test_directed_signed(self):
        for q in [F(1)+F(1,2**26),-F(1)-F(1,2**26),F(1,2**48),F(0),F(1,3)]:self.assertLessEqual(F(down(q)),q);self.assertGreaterEqual(F(up(q)),q)
    def test_half_inverse_cell(self):
        for i in range(0x7bff+1):
            x=struct.unpack('<e',struct.pack('<H',i))[0];nextx=struct.unpack('<e',struct.pack('<H',i+1))[0] if i<0x7bff else 65536.
            prev=struct.unpack('<e',struct.pack('<H',i-1))[0] if i else -2**-24
            self.assertGreaterEqual(F(x)*F(1,1024)+F(1,2**25),max(F(nextx)-F(x),F(x)-F(prev))/2)
    def test_dot_cancellation(self):
        for x,y in [([65504,65504,2**-24], [65504,-65504,2**-24]),([2**-24]*64,[-2**-24]*64),([1,1,1],[1,2**-24,-1])]:
            l,u=dot_interval(x,y);v=sum(F(a)*F(b) for a,b in zip(x,y));self.assertLessEqual(l,v);self.assertGreaterEqual(u,v)
    def test_dyadic_residual_exact(self):
        rng=random.Random(117)
        for _ in range(1000):
            s=struct.unpack('<e',struct.pack('<H',rng.randrange(0x7c00)))[0];c=rng.randrange(-64,64);w=rn16(rng.uniform(-1000,1000));r=w-c*s
            for a in [3,-1,1]:r-=a*s
            self.assertEqual(F(r),F(w)-F(c+3-1+1)*F(s))
    def test_pruning_ties(self):
        true=[F(7),F(4),F(4),F(1)];upper=[F(8),F(4),F(4),F(3)];seed_lower=[F(6),F(4)];t=sorted(seed_lower,reverse=True)[1]
        self.assertTrue(all(upper[i]>=t for i,z in enumerate(true) if z>=4))
    def test_signed_zero(self):
        self.assertNotEqual(struct.pack('<e',0.),struct.pack('<e',-0.))
    def test_acc_reject(self):
        with self.assertRaises(ValueError):acc_bound(65537)
    def test_exact_half_round(self):
        self.assertEqual(half_rn_exact(F(1)+F(1,2048)),1.)
        self.assertEqual(half_rn_exact(F(1)+F(3,2048)),1.+2/1024)
        self.assertEqual(half_rn_exact(F(1,2**25)),0.)
        self.assertEqual(half_rn_exact(F(3,2**25)),2**-23)
        self.assertEqual(half_rn_exact(F(65520)),math.inf)
    def test_cancellation_overflow_fixture(self):
        # h=(1,1), w=(a,-a); exact dot=0, CS radius=2*a.
        # A conservative interval overflowing half is not a wrong bound.
        for a,overflow in [(65504,True),(8192,False)]:
            h=[F(1),F(1)];w=[F(a),-F(a)]
            self.assertEqual(sum(x*y for x,y in zip(h,w)),0)
            radius=F(2*a)*(1+F(acc_bound(128)))
            self.assertEqual(math.isinf(half_rn_exact(radius)),overflow)
            self.assertEqual(math.isinf(half_rn_exact(-radius)),overflow)
        self.assertTrue(math.isfinite(half_rn_exact(F(2*65504,8)*(1+F(acc_bound(128))))))
    def test_interval_rounding_boundary(self):
        # Exact midpoint at 1+2^-11; either side must not certify same value.
        a=F(1)+F(1,2048);self.assertNotEqual(rn16(a-F(1,2**20)),rn16(a+F(1,2**20)))
if __name__=='__main__':unittest.main()
