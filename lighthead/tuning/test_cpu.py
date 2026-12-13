import unittest,sys,json,tempfile
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from .search import candidates,split_indices,admissible,canonical
from . import runtime
BASE=dict(block_shape=[16,128,64],warp_shape=[16,32,64],num_stages=3,num_ctas_per_sm=1,use_stream_k=True,mma_type='mma',evict_weights_first=True)
class Test(unittest.TestCase):
    def test_shapes(self):
        for m in (1,2,4,8,16):
            xs=candidates(BASE,m,151936,4096,32);self.assertTrue(xs);self.assertLessEqual(len(xs),32)
            self.assertTrue(all(admissible(x,151936,4096) for x in xs));self.assertEqual(len(xs),len({canonical(x) for x in xs}));self.assertTrue(BASE['use_stream_k'])
    def test_bound(self):
        self.assertFalse(admissible(BASE,151936,4096));x=dict(BASE,use_stream_k=False,use_f16_accum=True);self.assertFalse(admissible(x,151936,4096));self.assertFalse(admissible(dict(BASE,use_stream_k=False,warp_shape=[16,32,32]),151936,4096))
    def test_split(self):
        for m in (1,2,4,8,16):
            a,b=split_indices(384,m,12,64);self.assertTrue(a and b);self.assertFalse(set(sum(a,[]))&set(sum(b,[])));self.assertTrue(all(len(x)==m for x in a+b));self.assertLess(max(sum(a,[])),min(sum(b,[])))
        with self.assertRaises(ValueError):split_indices(16,16,1,1)
    def test_bind(self):
        class Layer:
            def forward(self,x,compute_config=None,tuning_config=None):return compute_config,tuning_config
        l=Layer();h=SimpleNamespace(layers=[l]);c=dict(BASE,use_stream_k=False)
        with patch.object(runtime,'check_config'):
            undo=runtime.bind(h,{'2':c});self.assertEqual(l.forward(SimpleNamespace(shape=(2,8))),(runtime.COMPUTE,c));self.assertEqual(l.forward(SimpleNamespace(shape=(1,8))),(None,None));undo();self.assertEqual(l.forward(None),(None,None))
    def test_config(self):
        with patch.object(runtime,'heuristic',return_value=BASE),patch.object(runtime,'meta',return_value=SimpleNamespace(shape_n=151936,shape_k=4096)):
            runtime.check_config(None,1,dict(BASE,use_stream_k=False))
            with self.assertRaises(RuntimeError):runtime.check_config(None,1,dict(BASE,use_stream_k=False,mma_type='wgmma'))
    def test_load_plan(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'p.json';h=SimpleNamespace(layers=[None]);z=dict(schema=runtime.SCHEMA,contract=runtime.CONTRACT,complete=True,source='captured_rows_regrouped',identity={'a':1},shapes={'1':dict(config=None,holdout_bad=0,initial_holdout_bad=0,forced_fallback_ok=True,holdout_batches=2)})
            p.write_text(json.dumps(z))
            with patch.object(runtime,'identity',return_value={'a':1}):
                self.assertEqual(runtime.load_plan(p,h,'a','v',[1]),{'1':None});z['source']='synthetic';p.write_text(json.dumps(z));self.assertRaises(RuntimeError,runtime.load_plan,p,h,'a','v',[1])
    def test_initial_gate(self):
        from .interval_audit import clean
        self.assertTrue(clean(dict(initial_bound_bad=0,initial_meta_bad=0,approx_bad=12345)))
        self.assertFalse(clean(dict(initial_bound_bad=1,initial_meta_bad=0,approx_bad=0)))
        self.assertFalse(clean(dict(initial_bound_bad=0,initial_meta_bad=1,approx_bad=0)))
    def test_plan_rejects_missing_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'p.json';h=SimpleNamespace(layers=[None]);z=dict(schema=runtime.SCHEMA,contract=runtime.CONTRACT,complete=True,source='captured_rows_regrouped',identity={'a':1},shapes={'1':dict(config=None,holdout_bad=0,initial_holdout_bad=0,forced_fallback_ok=True,holdout_batches=2)})
            with patch.object(runtime,'identity',return_value={'a':1}):
                for field in ('initial_holdout_bad','forced_fallback_ok','holdout_bad'):
                    q=json.loads(json.dumps(z));del q['shapes']['1'][field];p.write_text(json.dumps(q))
                    with self.assertRaises(RuntimeError):runtime.load_plan(p,h,'a','v',[1])
                q=dict(z,schema=131);p.write_text(json.dumps(q))
                with self.assertRaises(RuntimeError):runtime.load_plan(p,h,'a','v',[1])
if __name__=='__main__':unittest.main()
