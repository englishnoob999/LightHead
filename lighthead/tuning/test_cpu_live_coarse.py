import json
import tempfile
from unittest.mock import patch
import unittest
from pathlib import Path
from types import SimpleNamespace
from .live_coarse import (enabled,settings,gain,faster_pair,cache_file,
                          read_result,payload_bytes,_config_error,SCHEMA,tune)


class CoarseTuneTests(unittest.TestCase):
    def test_opt_in(self):
        self.assertFalse(enabled({}))
        self.assertTrue(enabled({'LIGHTHEAD_COARSE_TUNE':'1'}))
        self.assertEqual(settings({})['min_m'],16)
        self.assertEqual(settings({'LIGHTHEAD_COARSE_TUNE_MAX_CANDIDATES':'48'})['max_candidates'],48)
        with self.assertRaises(ValueError):settings({'LIGHTHEAD_COARSE_TUNE_ITERS':'0'})

    def test_pair_threshold(self):
        self.assertAlmostEqual(gain(800,600),.25)
        self.assertTrue(faster_pair(800,700,.875))
        self.assertFalse(faster_pair(800,795,.99))
        self.assertFalse(faster_pair(800,810,.9))
        self.assertFalse(faster_pair(800,700,float('nan')))
        with self.assertRaises(ValueError):gain(0,1)

    def test_cache_identity_and_validation(self):
        with tempfile.TemporaryDirectory() as root:
            p=cache_file(root,{'gpu':'a'},32,settings({}))
            self.assertNotEqual(p,cache_file(root,{'gpu':'b'},32,settings({})))
            self.assertNotEqual(p,cache_file(root,{'gpu':'a'},16,settings({})))
            self.assertNotEqual(p,cache_file(root,{'gpu':'a'},32,settings({'LIGHTHEAD_COARSE_TUNE_ITERS':'16'})))
            self.assertIsNone(read_result(p))
            p.parent.mkdir(parents=True)
            r=dict(schema=SCHEMA,config=None,baseline_us=800.,selected_us=800.,measured=0)
            p.write_text(json.dumps(r));self.assertEqual(read_result(p),r)
            r['selected_us']=900.;p.write_text(json.dumps(r));self.assertIsNone(read_result(p))
            r['selected_us']=700.;p.write_text(json.dumps(r));self.assertIsNone(read_result(p))
            r['config']={'block_shape':[16,128,64]};p.write_text(json.dumps(r))
            self.assertEqual(read_result(p),r)
            del r['measured'];p.write_text(json.dumps(r));self.assertIsNone(read_result(p))

    def test_tune_cache_rechecks_selected_config(self):
        class Layer:
            def forward(self,x,compute_config=None,tuning_config=None):pass
        layer=Layer()
        layer.weight=layer.weight_scale=SimpleNamespace(numel=lambda:10,element_size=lambda:2)
        head=SimpleNamespace(layers=[layer],w=SimpleNamespace(device='cuda'))
        meta=SimpleNamespace(b_dtype=SimpleNamespace(num_bits=5),to_str=lambda:'cfg')
        cfg={'example':1}
        result=dict(schema=SCHEMA,config=cfg,baseline_us=800.,selected_us=700.,measured=1)
        fake_torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda _:None,empty_cache=lambda:None))
        with tempfile.TemporaryDirectory() as root, patch.dict('sys.modules',{'torch':fake_torch}), \
             patch('lighthead.tuning.runtime.meta',return_value=meta), \
             patch('lighthead.tuning.runtime.check_config') as check, \
             patch('lighthead.tuning.runtime.startup_check') as fresh, \
             patch('lighthead.tuning.live_coarse.tune_shape',return_value=result) as search, \
             patch('builtins.print'):
            plans,records=tune(head,[8,32],{'gpu':'a'},root,settings({}))
            self.assertEqual(plans,{'32':cfg})
            self.assertFalse(records['32']['cache_hit'])
            search.assert_called_once()
            plans,records=tune(head,[32],{'gpu':'a'},root,settings({}))
            self.assertTrue(records['32']['cache_hit'])
            self.assertEqual(plans,{'32':cfg})
            search.assert_called_once()
            check.assert_called_once_with(layer,32,cfg)
            fresh.assert_called_once_with(head,{'32':cfg})

    def test_payload_and_fatal_errors(self):
        def tensor(n,size):return SimpleNamespace(numel=lambda:n,element_size=lambda:size)
        self.assertEqual(payload_bytes(SimpleNamespace(weight=tensor(100,4),weight_scale=tensor(10,2))),420)
        self.assertTrue(_config_error(ValueError('unsupported geometry')))
        self.assertFalse(_config_error(ValueError('CUDA error: illegal memory access')))
        self.assertFalse(_config_error(RuntimeError('unknown runtime failure')))


if __name__=='__main__':unittest.main()
