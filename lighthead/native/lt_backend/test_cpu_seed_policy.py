import unittest
from .seed_policy import performance_seed_mode,resolve_seed_mode

class TestPolicy(unittest.TestCase):
    def test_default(self):
        self.assertEqual(performance_seed_mode(enabled=True,env={}), 'auto')
        self.assertEqual(resolve_seed_mode('auto',4),'native')
        self.assertEqual(resolve_seed_mode('auto',8),'directed')
    def test_strict(self):
        self.assertEqual(performance_seed_mode(enabled=False,env={'LIGHTHEAD_SEED_MODE':'directed'}),'native')
        self.assertEqual(resolve_seed_mode('directed',1),'native')
        self.assertEqual(resolve_seed_mode('directed',32,snapshots=True),'native')
    def test_explicit_native(self):
        self.assertEqual(resolve_seed_mode(performance_seed_mode(enabled=True,env={'LIGHTHEAD_SEED_MODE':'native'}),64),'native')
    def test_split_seed_compatibility(self):
        self.assertEqual(resolve_seed_mode('auto',64,seed_rows=8),'native')
        self.assertEqual(resolve_seed_mode('rowwise_splitk',64),'rowwise_splitk')
    def test_tp1_exact_rescore_default(self):
        from lighthead.integration.defaults import validate_tp1_rescore,exact_direct_shape
        self.assertEqual(validate_tp1_rescore('auto',tp=1,dtype='half'),'auto')
        for kw in ({'tp':2},{'tp':1,'performance':False},{'tp':1,'speculative':True},
                   {'tp':1,'dtype':'bfloat16'},{'tp':1,'split_bits':5}):
            self.assertEqual(validate_tp1_rescore('auto',**kw),'native')
        self.assertFalse(exact_direct_shape('auto',8,fp16=True))
        self.assertTrue(exact_direct_shape('auto',16,fp16=True))
        self.assertFalse(exact_direct_shape('auto',32,fp16=True,softcap=True))
        self.assertFalse(exact_direct_shape('auto',32,fp16=True,signature_fallback=True))
        self.assertFalse(exact_direct_shape('native',32,fp16=True))
        self.assertTrue(exact_direct_shape('direct_exact',8,fp16=True))
        self.assertTrue(exact_direct_shape('direct_token',8,fp16=True))
        self.assertEqual(validate_tp1_rescore('direct_token',tp=1,dtype='half'),'direct_token')
        for kw in ({'tp':2},{'tp':1,'speculative':True},{'tp':1,'performance':False}):
            with self.assertRaises(ValueError):validate_tp1_rescore('direct_token',**kw)
    def test_invalid(self):
        with self.assertRaises(ValueError):performance_seed_mode(enabled=True,env={'LIGHTHEAD_SEED_MODE':'garbage'})
    def test_interval_kth_is_lower_bound(self):
        import itertools
        low=[-1.,2.,3.];high=[3.,4.,5.]
        for values in itertools.product(*zip(low,high)):
            for k in (1,2,3):
                self.assertLessEqual(sorted(low,reverse=True)[k-1],sorted(values,reverse=True)[k-1])
if __name__=='__main__':unittest.main()
