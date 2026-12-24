import unittest
from unittest.mock import patch
from .seed_comparison import SEEDS,SeedComparison,enabled,eligible_geometry,candidate_metrics,seed_counts

class TestComparison(unittest.TestCase):
    def test_default_disabled(self):
        self.assertFalse(enabled({}));self.assertTrue(enabled({'LIGHTHEAD_SEED_COMPARE':'1'}))
    def test_geometry(self):
        self.assertTrue(eligible_geometry(3,4,100,20,[20]*4))
        self.assertFalse(eligible_geometry(1,4,100,20,[20]*4))
        self.assertFalse(eligible_geometry(3,4,100,20,[20,33,20,20]))
        self.assertFalse(eligible_geometry(3,4,100,33,[20]*4))
        self.assertFalse(eligible_geometry(3,4,60,20,[20]*4))
    def test_custom_seed_counts(self):
        p=SeedComparison.from_env({'LIGHTHEAD_SEED_COMPARE_COUNTS':'32,20,24,28,20'})
        self.assertEqual(p.seeds,(20,24,28,32))
        self.assertTrue(eligible_geometry(32,32,100,20,[20]*32,p.seeds))
        self.assertFalse(eligible_geometry(32,32,100,20,[21]*32,p.seeds))
        self.assertEqual(p.summary()['seed_counts'],[20,24,28,32])
        with self.assertRaises(ValueError):seed_counts('0,20')
        with self.assertRaises(ValueError):seed_counts('257')
        with self.assertRaises(ValueError):seed_counts('')
    def test_counts(self):
        v=candidate_metrics(32,[4,8],[1,3],[33,35])
        self.assertEqual(v['initial_nonseed'],6)
        self.assertEqual(v['initial_with_seed'],38)
        self.assertEqual(v['terminal_nonseed'],2)
        self.assertEqual(v['terminal_with_seed'],34)
        self.assertEqual(v['retained'],34)
        self.assertEqual(v['initial_with_seed_max'],40)
    def test_sampling_and_limit(self):
        p=SeedComparison(every=2,limit=1)
        self.assertTrue(p.should_sample(4,8))
        self.assertTrue(p.should_sample(4,8))
        with patch('builtins.print'):
            p.add(4,8,{s:{'screen_us':10+s,'bad':0} for s in SEEDS},[20]*4)
        self.assertFalse(p.should_sample(4,8))
        self.assertTrue(p.should_sample(5,8))
        q=p.summary()
        self.assertEqual(q['shapes'][0]['seeds']['32']['screen_us'],42)
        self.assertEqual(q['shapes'][0]['k_min'],20)
        self.assertEqual(q['limit_per_m_q'],1)
        p.reset();self.assertTrue(p.should_sample(4,8))
if __name__=='__main__':unittest.main()
