"""CPU test of paired timing aggregation (CUDA timing tested on real serving)."""
import contextlib
import io
import unittest
from .speculative_profile import SpecDeviceProfile


class ProfileAggregation(unittest.TestCase):
    def test_grouped_by_rank_shape_status_and_forcing(self):
        p=SpecDeviceProfile()
        f=io.StringIO()
        with contextlib.redirect_stdout(f):
            p.add(0,128,119,1,False,{'lh_us':1500.,'stock_us':1000.})
            p.add(0,128,121,1,False,{'lh_us':1700.,'stock_us':1200.})
            p.add(0,128,128,0,True,{'lh_us':4000.,'stock_us':1000.})
            p.add(1,128,120,1,False,{'lh_us':1800.,'stock_us':1100.})
        self.assertIn('status=1 forced=0 samples=2 mean_M=120.0 lh_us=1600.0 stock_us=1100.0',f.getvalue())
        self.assertEqual(len(p.data),3)


if __name__=='__main__':unittest.main()
