import unittest
from unittest.mock import patch
from .ordinary_timing import OrdinaryTiming, enabled

class TestTiming(unittest.TestCase):
    def test_disabled(self):
        self.assertFalse(enabled({}))
        self.assertTrue(enabled({'LIGHTHEAD_ORDINARY_TIMING':'1'}))
    def test_independent_m_sampling(self):
        p=OrdinaryTiming(3)
        self.assertEqual([p.should_sample(5,8) for _ in range(4)],[True,False,True,False])
        self.assertTrue(p.should_sample(6,8))
        self.assertTrue(p.should_sample(5,16))
    def test_summary_and_reset(self):
        p=OrdinaryTiming(2)
        with patch('builtins.print'):
            p.add(5,8,0,{'graph_us':10,'native_rescue_us':3},{'native':1,'pending':2})
            p.add(5,8,0,{'graph_us':20,'native_rescue_us':1},{'native':0,'pending':1})
            p.add(5,8,3,{'graph_us':30},{'native':0})
        a,b=p.summary()
        self.assertEqual(a['mean_us'],{'graph_us':15,'native_rescue_us':2})
        self.assertEqual(a['branch_totals'],{'native':1,'pending':3})
        self.assertEqual(a['conditional_mean_us'],{'native_rescue_us':3})
        self.assertEqual(b['route'],3)
        p.reset()
        self.assertEqual(p.summary(),[])
        self.assertTrue(p.should_sample(5,8))
    def test_uninstrumented_path(self):
        p=OrdinaryTiming(2)
        p.observe(object(),4)
        self.assertEqual(p.summary(),[])
if __name__=='__main__':unittest.main()
