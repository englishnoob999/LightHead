import unittest
from unittest.mock import patch
from .ordinary_timing import OrdinaryTiming, enabled, screening_spans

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
    def test_screening_spans(self):
        class Event:
            def __init__(self,t):self.t=t
            def elapsed_time(self,other):return other.t-self.t
        e=[Event(t) for t in (0,1,3,6,10,15)]
        self.assertEqual(screening_spans(e),dict(
            coarse_us=1000,seed_us=2000,initial_bounds_us=3000,
            refine_us=4000,validate_us=5000))
        e[3]=None # no event recorded inside the fused kernel
        self.assertEqual(screening_spans(e,True),dict(
            coarse_us=1000,seed_us=2000,initial_refine_us=7000,validate_us=5000))
    def test_stage_metrics_are_averaged(self):
        p=OrdinaryTiming()
        with patch('builtins.print'):
            p.add(31,32,0,{'coarse_us':10,'initial_candidates_per_row':40},{})
            p.add(31,32,0,{'coarse_us':12,'initial_candidates_per_row':50},{})
        self.assertEqual(p.summary()[0]['mean_us'],{'coarse_us':11})
        self.assertEqual(p.summary()[0]['candidate_means'],{'initial_candidates_per_row':45})
    def test_uninstrumented_path(self):
        p=OrdinaryTiming(2)
        p.observe(object(),4)
        self.assertEqual(p.summary(),[])
if __name__=='__main__':unittest.main()
