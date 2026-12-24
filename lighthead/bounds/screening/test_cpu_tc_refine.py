"""Exact rational checks of the integer residual certificate's algebra."""
import random
import unittest
from fractions import Fraction


class IntegerResidualProof(unittest.TestCase):
    def test_signed_digits_and_error_certificate(self):
        for q in range(-16256,16257):
            hi=(q+64)>>7;lo=q-128*hi
            self.assertTrue(-127<=hi<=127 and -64<=lo<=63)
            self.assertEqual(q,128*hi+lo)
        self.assertLess(16256*512,2**24)
        rng=random.Random(812)
        for _ in range(100):
            x=[Fraction(rng.randrange(-65504,65505),1024) for _ in range(64)]
            sign=[rng.choice((-1,1)) for _ in x]
            xs=Fraction(1,128);ws=Fraction(rng.randrange(1,32),1024)
            q=[max(-16256,min(16256,round(t/xs))) for t in x]
            hi=[(v+64)>>7 for v in q];lo=[v-128*u for u,v in zip(hi,q)]
            z=128*sum(a*b for a,b in zip(hi,sign))+sum(a*b for a,b in zip(lo,sign))
            err=sum(abs(a-xs*b) for a,b in zip(x,q))
            upper=(xs*z+err)*ws
            self.assertGreaterEqual(upper,ws*sum(a*b for a,b in zip(x,sign)))


if __name__=='__main__':unittest.main()
