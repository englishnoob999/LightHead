import tempfile
from pathlib import Path
import unittest
from . import refactor_benchmark as r, server_benchmark as b
from lighthead.utils.common import write


class RefactorBenchmarkTests(unittest.TestCase):
    def test_four_routes_use_proven_flags_and_stock_reuse(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);dataset=p/'spec_bench.jsonl';dataset.write_text('{}\n')
            a=r.parser().parse_args(['--out',str(p/'out'),'--input-dataset',str(dataset),'--reuse-stock-root',str(p/'stock')])
            self.assertEqual(len(r.CASES),4)
            for c in r.CASES:
                source=p/'stock'/c.key/'attempt-001'
                source.mkdir(parents=True);write(source/'manifest.json',{'complete':True})
                args=b.parser().parse_args(r.command(a,c,a.out/c.key)[2:]);b.validate(args)
                self.assertEqual(args.reuse_stock,source)
                self.assertEqual(b.device_requested(args),c.tp==2 and c.draft is None)
                self.assertEqual(b.device_requested(args,speculative=True),c.tp==2 and bool(c.draft))
                self.assertFalse(args.coverage_audit)
                self.assertFalse(args.spec_shadow)
                if c.tp==2 and c.draft:self.assertEqual(args.tp2_spec_draft_mode,'native')

    def test_separate_natural_audit_and_shadow(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);dataset=p/'spec_bench.jsonl';dataset.write_text('{}\n')
            a=r.parser().parse_args(['--out',str(p/'out'),'--input-dataset',str(dataset),'--audit-only'])
            for c in r.CASES:
                args=b.parser().parse_args(r.command(a,c,a.out/c.key)[2:]);b.validate(args)
                self.assertEqual(args.coverage_audit,c.draft is None)
                self.assertEqual(args.spec_shadow,bool(c.draft))
                env=b.server_env(args,'lighthead',base={})
                if c.draft is None and c.tp==1:self.assertIn('LIGHTHEAD_SERVING_DIAGNOSTICS_FILE',env)
                if c.draft is None and c.tp==2:self.assertEqual(env['LIGHTHEAD_TP2_DEVICE_COVERAGE'],'1')
                self.assertNotIn('LIGHTHEAD_TP2_DEVICE_COVERAGE',b.server_env(args,'stock',base={}))

    def test_comparison_requires_identical_configuration(self):
        old=dict(server_command=['serve'],settings=dict(tp=2,repeats=1,out='old',tp2_spec_device_fallback=True))
        new=dict(server_command=['serve'],settings=dict(tp=2,repeats=3,out='new',tp2_spec_device_fallback=True,coverage_audit=False))
        self.assertIsNone(r.compatible(old,new))
        new['settings']['tp2_spec_device_fallback']=False
        self.assertEqual(r.compatible(old,new),'settings')
