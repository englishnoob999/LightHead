import unittest
from contextlib import redirect_stdout
from io import StringIO
from .spec_timing import SpecTiming


class TestSpecTiming(unittest.TestCase):
    def test_paired_means(self):
        p=SpecTiming()
        out=StringIO()
        with redirect_stdout(out):
            p.add('target',29,32,{'lh_us':100.,'stock_us':80.},True)
            for _ in range(7):
                p.add('target',31,32,{'lh_us':120.,'stock_us':100.},True)
            p.add('draft',16,16,{'lh_us':20.,'stock_us':30.},False)
        self.assertIn('target Q=32 samples=8 mean_M=30.8 mismatches=0 lh_us=117.5 stock_us=97.5',out.getvalue())
        self.assertIn('draft Q=16 samples=1 mean_M=16.0 mismatches=1',out.getvalue())


if __name__=='__main__':unittest.main()
