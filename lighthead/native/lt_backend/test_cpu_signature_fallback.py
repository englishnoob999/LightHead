"""CPU regressions for strict-first, bitwise-only Native descriptor discovery."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from . import native
from .gate import validated_caps
from .native_record import validate_native_record
from .test_cpu import q, CAPS


def relaxed_q(m):
    z=q(m)
    z['signature_policy']='bitwise_fallback'
    z['full_algo']['kernels']=['different_full']
    for r in z['records']:
        r['kernels']=['different_gathered']
        r['kernel_match']=False
    return z


class SignatureFallbackTests(unittest.TestCase):
    def test_strict_success_is_never_researched(self):
        b=Mock(m=32)
        full={'descriptor':'00'}
        records=[dict(capacity=2048,qualified=True)]
        with patch.object(native,'discover_descriptor',return_value=(full,records)) as discover:
            self.assertEqual(native.select_qualified_descriptor(b,None,[2048],None,None,None,None,32,['stock'],allow_signature_fallback=True),(full,records,False))
            self.assertEqual(discover.call_count,1)
            self.assertTrue(discover.call_args.kwargs['strict'])
            b.drop.assert_not_called()

    def test_only_failed_shape_tries_bitwise_fallback(self):
        b=Mock(m=32,plans={1024:object()})
        full={'descriptor':'00'}
        records=[dict(capacity=2048,qualified=True)]
        for strict_result in ((None,[]),({'descriptor':'01'},[dict(capacity=2048,qualified=False)])):
            with patch.object(native,'discover_descriptor',side_effect=[strict_result,(full,records)]) as discover:
                self.assertEqual(native.select_qualified_descriptor(b,None,[2048],None,None,None,None,32,['stock'],allow_signature_fallback=True),(full,records,True))
                self.assertEqual([c.kwargs['strict'] for c in discover.call_args_list],[True,False])
        b.drop.assert_called_with(1024)

    def test_strict_mode_never_relaxes(self):
        b=Mock(m=64)
        with patch.object(native,'discover_descriptor',return_value=(None,[])) as discover:
            with self.assertRaisesRegex(RuntimeError,'no full strict Lt'):
                native.select_qualified_descriptor(b,None,[4096],None,None,None,None,32,['stock'])
            discover.assert_called_once()

    def test_no_bitwise_match_fails_closed(self):
        b=Mock(m=64,plans={})
        with patch.object(native,'discover_descriptor',return_value=(None,[])) as discover:
            with self.assertRaisesRegex(RuntimeError,'bitwise signature fallback also unavailable'):
                native.select_qualified_descriptor(b,None,[4096],None,None,None,None,32,['stock'],allow_signature_fallback=True)
            self.assertEqual(discover.call_count,2)

    def test_fallback_search_continues_if_final_capacity_fails(self):
        b=Mock(m=32,plans={1024:object()})
        b.full=[0,1]
        fields=dict(kernel_match=False,eager_bits_bad=0,graph_bits_bad=0,conditional_bits_bad=0)
        records=[dict(capacity=1024,qualified=True,**fields),dict(capacity=2048,qualified=True,**fields)]
        with patch.object(native,'test_full',side_effect=[{'descriptor':'00'},{'descriptor':'01'}]) as full_test,patch.object(native,'test_cap',side_effect=[records[0],dict(capacity=2048,qualified=False,**fields),*records]) as cap_test:
            full,actual=native.discover_descriptor(b,None,[1024,2048],None,None,None,None,32,['stock'],strict=False)
            self.assertEqual(full,{'descriptor':'01'})
            self.assertEqual(actual,records)
            self.assertTrue(all(c.kwargs['require_kernel_match'] is False for c in full_test.call_args_list+cap_test.call_args_list))
            b.drop.assert_called_once_with(1024)

    def test_relaxed_record_requires_explicit_enable(self):
        z=relaxed_q(16)
        with self.assertRaises(RuntimeError):validate_native_record(z,16)
        with self.assertRaises(RuntimeError):validated_caps(z,16,CAPS,32,'all')
        validate_native_record(z,16,allow_signature_fallback=True)
        self.assertEqual(validated_caps(z,16,CAPS,32,'all',allow_signature_fallback=True),CAPS)

    def test_relaxed_record_keeps_every_bit_check(self):
        z=relaxed_q(16)
        for key,val in [('eager_bits_bad',1),('graph_bits_bad',1),('tested_values',0),('kernels',[])]:
            bad=copy.deepcopy(z);bad['full_algo'][key]=val
            with self.subTest(full=key),self.assertRaises(RuntimeError):
                validate_native_record(bad,16,allow_signature_fallback=True)
        for key,val in [('eager_bits_bad',1),('graph_bits_bad',1),('conditional_bits_bad',1),('tested_values',0),('kernel_match',True),('kernels',[]),('descriptor','ff')]:
            bad=copy.deepcopy(z);bad['records'][0][key]=val
            with self.subTest(cap=key),self.assertRaises(RuntimeError):
                validated_caps(bad,16,CAPS,32,'all',allow_signature_fallback=True)
        bad=copy.deepcopy(z);bad['native']=[]
        with self.assertRaises(RuntimeError):validated_caps(bad,16,CAPS,32,'all',allow_signature_fallback=True)

    def test_startup_cache_and_fresh_recheck(self):
        from lighthead.integration.public_runtime import native_startup
        z=relaxed_q(16);b=Mock()
        with tempfile.TemporaryDirectory() as root,patch('lighthead.integration.native_qualify_worker.qualify_isolated',return_value={16:z}) as discover,patch.object(native,'restore',return_value=(b,['fresh'])) as restore:
            args=(root,{},None,None,16,CAPS,32,8,None,0,32,1024)
            r=native_startup(*args,allow_signature_fallback=True)
            self.assertFalse(r[3]);self.assertEqual(r[2],CAPS)
            self.assertTrue(discover.call_args.kwargs['allow_signature_fallback'])
            self.assertTrue(restore.call_args.kwargs['allow_signature_fallback'])
            self.assertTrue(restore.call_args.kwargs['verify_stock'])
            file=next(Path(root).glob('*.json'))
            self.assertEqual(json.loads(file.read_text())['qualification']['signature_policy'],'bitwise_fallback')
            self.assertTrue(native_startup(*args,allow_signature_fallback=True)[3])
            discover.assert_called_once()
            # The same record cannot be consumed in strict mode.
            from lighthead.integration.public_runtime import _native_entry
            self.assertIsNone(_native_entry(root,{},16,CAPS,32,1024)[1])
        with tempfile.TemporaryDirectory() as root,patch('lighthead.integration.native_qualify_worker.qualify_isolated',return_value={16:z}),patch.object(native,'restore',side_effect=RuntimeError('cached Lt recheck failed cap=1024')):
            args=(root,{},None,None,16,CAPS,32,8,None,0,32,1024)
            self.assertEqual(native_startup(*args,allow_signature_fallback=True)[2],[])
            self.assertEqual(list(Path(root).glob('*.json')),[])


if __name__=='__main__':unittest.main()
