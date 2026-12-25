"""Independent exhaustive FP16 rank and tiled selection proof checks."""
import math
import random
import struct
import unittest


def rank(bits):
    magnitude=bits&32767
    if magnitude==0:bits=0
    elif magnitude>31744:bits=64512
    return 65535^bits if bits&32768 else bits^32768


def value(bits):
    x=struct.unpack("<e",struct.pack("<H",bits))[0]
    return -math.inf if math.isnan(x) else x


class TiledSeedOrderTest(unittest.TestCase):
    def test_all_half_bits_monotone_and_zero(self):
        ordered=sorted(range(65536),key=rank)
        vals=[value(b) for b in ordered]
        self.assertTrue(all(a<=b for a,b in zip(vals,vals[1:])))
        self.assertEqual(rank(0),rank(32768))
        self.assertGreater(min(map(rank,ordered)),0)

    def test_tiled_winners_and_tail(self):
        rng=random.Random(271)
        n=5003;b=1024;s=48;k2=64
        bits=[rng.randrange(65536) for _ in range(n)]
        bits[-3:]=[31744]*3
        expected=sorted(range(n),key=lambda i:(value(bits[i]),-i),reverse=True)[:s]
        merged=[]
        for start in range(0,n,b):
            local=[(rank(bits[i])<<10)|(b-1-(i-start)) for i in range(start,min(start+b,n))]
            local.extend([0]*(b-len(local)))
            for key in sorted(local,reverse=True)[:k2]:
                if not key:continue
                i=start+b-1-(key&(b-1))
                merged.append(((key>>10)<<32)|(4294967295-i))
        actual=[4294967295-(key&4294967295) for key in sorted(merged,reverse=True)[:s]]
        self.assertEqual(actual,expected)
