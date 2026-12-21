"""CPU contracts for development options and independent result reporting."""
import contextlib,csv,io,json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from lighthead.evaluate import parser,selection,external_identity
from lighthead.hardware import profile
from lighthead.tuning.runtime import plan_digest,load_plan
from lighthead.core.variant.spec import parse_variant
from lighthead.benchmarks.results import report

class WorkflowTests(unittest.TestCase):
    def test_defaults(self):
        with patch.dict(os.environ,{'LIGHTHEAD_HUMMING_AUTOTUNE':'0'}):a=parser().parse_args([])
        self.assertFalse(a.humming_autotune);self.assertIsNone(a.dispatch_search);self.assertEqual(a.batch_sizes,[1,2,4,8,16]);self.assertEqual(a.residual_stages,3)
    def test_feature_switches(self):
        a=parser().parse_args(['--humming-autotune','--no-dispatch-search','--no-fused-refinement','--no-hierarchical-seed','--residual-stages','2'])
        self.assertTrue(a.humming_autotune);self.assertFalse(a.dispatch_search);self.assertFalse(a.fused_refinement);self.assertFalse(a.hierarchical_seed);self.assertEqual(a.residual_stages,2)
    def test_quantization_ablation_flags(self):
        a=parser().parse_args(['--base-bits','3','--quant-objective','l4','--no-activation-weighting','--no-diagonal-scaling'])
        self.assertEqual((a.base_bits,a.quant_objective),(3,'l4'))
        self.assertFalse(a.activation_weighting);self.assertFalse(a.diagonal_scaling)
    def test_head_only(self):
        jobs,skip=selection(['stock','lighthead'],'head','topk');self.assertEqual(jobs,[('head','stock','topk'),('head','lighthead','topk')]);self.assertEqual(skip,[])
    def test_all(self):
        jobs,skip=selection(['all'],'head','all');self.assertIn(('head','qrita','filtered'),jobs);self.assertIn(('head','flashsampling','categorical'),jobs);self.assertTrue(all(j[0]=='head' for j in jobs));self.assertTrue(all(x['target']=='head' for x in skip))
    def test_unsupported(self):
        with self.assertRaises(ValueError):selection(['flashsampling'],'e2e','auto')
        with self.assertRaises(ValueError):selection(['all','stock'],'head','auto')
    def test_legacy_e2e_options_rejected(self):
        self.assertEqual(parser().parse_args([]).target,'head')
        for args in (['--target','e2e'],['--tp','2'],['--tp-strategy','representative']):
            with self.assertRaises(SystemExit):parser().parse_args(args)
    def test_no_tuning(self):
        self.assertEqual(load_plan(None,None,None,None,[1]),{});self.assertEqual(plan_digest(None),'humming_default_heuristics')
    def test_names(self):
        self.assertEqual(parse_variant('progressive_int5'),parse_variant('int5_residual3:fused:weighted_l3:signed'));self.assertEqual(parse_variant('progressive_int5_two_residuals'),parse_variant('int5_residual2:fused:weighted_l3:signed'))
    def test_gpu_defaults(self):
        p=profile((8,9),142,'NVIDIA L40S');self.assertTrue(p['tested_family']);self.assertEqual(p['refinement_ctas'],512);self.assertEqual(p['architecture'],'8.9')
        p=profile((9,0),132,'NVIDIA H100');self.assertFalse(p['tested_family']);self.assertEqual(p['refinement_ctas'],512);self.assertEqual(p['architecture'],'9.0')
        self.assertFalse(profile((8,9),80,'NVIDIA L4')['tested_family'])
        with self.assertRaises(RuntimeError):profile((7,5),40)
    def test_external_identity(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'file';p.write_text('first');a=external_identity(p);p.write_text('second');self.assertNotEqual(a,external_identity(p))
    def test_report_speed(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);jobs=[]
            for method,us in [('stock',100),('lighthead',40)]:
                p=root/method;p.mkdir();(p/'comparison.csv').write_text(f'm,method,suite,mean_us\n1,{method},topk,{us}\n');jobs.append(dict(target='head',method=method,path=str(p)))
            (root/'manifest.json').write_text(json.dumps(dict(metric='speed',complete=True,results=jobs)))
            with contextlib.redirect_stdout(io.StringIO()):report(root)
            with (root/'summary.csv').open() as f:rows=list(csv.DictReader(f))
            self.assertEqual(float(rows[1]['speedup_vs_stock_mean_ratio']),2.5);self.assertNotIn('validation_errors',rows[1])
if __name__=='__main__':unittest.main()
