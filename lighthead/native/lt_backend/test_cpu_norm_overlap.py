import unittest
from .norm_overlap import enabled,shapes

class NormOverlapPolicy(unittest.TestCase):
    def test_opt_in(self):
        self.assertFalse(enabled({}))
        self.assertEqual(shapes([1,16,32],{}),set())
        self.assertEqual(shapes([1,16,32],{'LIGHTHEAD_COARSE_NORM_OVERLAP':'1'}),{16,32})
    def test_min_m(self):
        self.assertEqual(shapes([1,8,16,32],{'LIGHTHEAD_COARSE_NORM_OVERLAP':'1',
                         'LIGHTHEAD_COARSE_NORM_MIN_M':'8'}),{8,16,32})
        with self.assertRaises(ValueError):
            shapes([16],{'LIGHTHEAD_COARSE_NORM_OVERLAP':'1','LIGHTHEAD_COARSE_NORM_MIN_M':'0'})

if __name__=='__main__':unittest.main()
