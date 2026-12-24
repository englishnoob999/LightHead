"""Optional rescue qualification is strictly additive; mandatory caps unchanged."""
import tempfile
import unittest
from unittest.mock import Mock,patch
from .small_native_policy import enabled,optional_capacities,rescue_capacities,choose_capacity


class SmallNativePolicy(unittest.TestCase):
    def test_additive_probe_grid(self):
        self.assertTrue(enabled({}))
        self.assertFalse(enabled({'LIGHTHEAD_TP1_SMALL_NATIVE':'0'}))
        self.assertEqual(optional_capacities(32,[1024,2048],2048,20),(64,128,256))
        self.assertEqual(optional_capacities(16,[128,1024],1024,20),(64,256))
        self.assertEqual(optional_capacities(32,[1024,2048],2048,20,enabled=False),())
        self.assertEqual(rescue_capacities([64,128,256,1024,2048],2048,20),(64,128,256,2048))
        self.assertEqual(rescue_capacities([1024,2048],2048,20),(1024,2048))
        self.assertEqual(rescue_capacities([1024,2048],2048,20,enabled=False),(2048,))
        with self.assertRaises(ValueError):rescue_capacities([64],2048,20)
        caps=(64,128,256,2048)
        for count,expected in [(0,0),(1,64),(64,64),(65,128),(128,128),(129,256),(257,2048),(2049,0)]:
            self.assertEqual(choose_capacity(count,caps),expected)
        self.assertEqual(choose_capacity(20,caps,valid=False),0)

    def test_optional_restore_failure_does_not_remove_base(self):
        from . import native
        from .test_cpu import q
        lib=Mock();lib.lib.hs_version.return_value=130001
        b=Mock();b.full.import_descriptor.return_value=0
        z=q(16);z['lt_version']=130001;z['full_algo']['attrs']={'algo_id':42}
        b.full.attrs.return_value=z['full_algo']['attrs']
        b.plans={64:object(),512:object(),1024:object()}
        b.drop.side_effect=lambda c:b.plans.pop(c)
        def result(cap,qualified):
            return dict(capacity=cap,qualified=qualified,eager_bits_bad=0,graph_bits_bad=0,
                conditional_bits_bad=0,tested_values=12,workspace=0)
        def cap_test(*args):
            c=args[2]
            if c==64:return result(c,False)
            return result(c,True)
        with patch.object(native,'Native',return_value=b),patch.object(native,'probes',return_value=(None,None,None,None)),patch.object(native,'test_full',return_value={'workspace':0}),patch.object(native,'test_cap',side_effect=cap_test):
            out,checks=native.restore(lib,None,16,[64,512,1024],z,32,8,None,4096,32,optional_caps=(64,))
            self.assertIs(out,b)
            self.assertEqual([r['capacity'] for r in checks],[512,1024])
            self.assertEqual(set(b.plans),{512,1024})
            b.drop.assert_called_once_with(64)
            b.close.assert_not_called()
        # Same failure is mandatory without an explicit optional set.
        with patch.object(native,'Native',return_value=b),patch.object(native,'probes',return_value=(None,None,None,None)),patch.object(native,'test_full',return_value={'workspace':0}),patch.object(native,'test_cap',side_effect=cap_test):
            with self.assertRaisesRegex(RuntimeError,'cached Lt recheck failed cap=64'):
                native.restore(lib,None,16,[64,512,1024],z,32,8,None,4096,32)
            b.close.assert_called_once()

    def test_startup_filters_missing_live_optional_plan(self):
        from . import native
        from .test_cpu import q
        from lighthead.integration.public_runtime import native_startup
        z=q(16);b=Mock(plans={512:object(),1024:object()})
        caps=[64,512,1024]
        with tempfile.TemporaryDirectory() as root,patch('lighthead.integration.native_qualify_worker.qualify_isolated',return_value={16:z}),patch.object(native,'restore',return_value=(b,[])):
            args=(root,{},None,None,16,caps,32,8,None,0,32,1024)
            result=native_startup(*args,optional_caps=(64,))
            self.assertEqual(result[2],[512,1024])
            result=native_startup(*args,optional_caps=(64,))
            self.assertTrue(result[3])
            self.assertEqual(result[2],[512,1024])
            with self.assertRaises(ValueError):native_startup(*args,optional_caps=(1024,))

if __name__=='__main__':unittest.main()
