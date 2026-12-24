import unittest
from .refine_balance_policy import balance_config,reference_jobs

class TestBalance(unittest.TestCase):
    def test_opt_in(self):
        self.assertIsNone(balance_config(64,100,env={}))
        env={'LIGHTHEAD_REFINE_BALANCE':'1'}
        self.assertEqual(balance_config(64,100,env=env),(512,4))
        self.assertIsNone(balance_config(8,100,env=env))
        self.assertIsNone(balance_config(64,100,env=env,snapshots=True))
        self.assertIsNone(balance_config(64,100,env=env,profile_counts=True))
        self.assertIsNone(balance_config(64,2**30,env=env))
    def test_exact_cover(self):
        for counts in ([0,0,0],[1,0,2],[999,9,0,-1,7],[128]*16):
            for active in range(len(counts)+1):
                for pool in (1,32,512):
                    size,jobs=reference_jobs(counts,128,active,pool,4)
                    seen=[(r,j) for r,a,b in jobs for j in range(a,b)]
                    expected=[(r,j) for r,c in enumerate(counts[:active]) for j in range(max(0,min(c,128)))]
                    self.assertEqual(seen,expected)
                    self.assertEqual(len(seen),len(set(seen)))
                    self.assertTrue(all(b-a<=size for r,a,b in jobs))
    def test_adaptive(self):
        self.assertEqual(reference_jobs([1,2,3],128,3,32,4)[0],1)
        self.assertEqual(reference_jobs([128,128],128,2,32,4)[0],4)
if __name__=='__main__':unittest.main()
