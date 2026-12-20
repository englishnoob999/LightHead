"""CPU-only pilot contracts; GPU candidate evaluation requires vLLM/Humming."""
import unittest
from lighthead.research.coarse_pilot import estimate_count, cost_score, rank_rows, benchmark_args
from lighthead.core.metadata.split_variant import head_variant

class CoarsePilot(unittest.TestCase):
    def test_stratified_union(self):
        point,upper=estimate_count(40,8,100,1000,10100)
        self.assertEqual(point,120.)
        self.assertGreater(upper,point)
        self.assertLessEqual(upper,10100)
        self.assertEqual(estimate_count(40,8,100,1000,1100),(48.,48.))
        self.assertGreater(estimate_count(0,0,100,1000,10100)[1],0)
        self.assertEqual(estimate_count(100,1000,100,1000,1100),(1100.,1100.))
        with self.assertRaises(ValueError):estimate_count(1,0,5,0,100)

    def test_cost_penalizes_work_and_overflow(self):
        base=cost_score(7,10000,16,32,[500],500,600,1024)
        more=cost_score(7,10000,16,32,[500,200],500,600,1024)
        uncertain=cost_score(7,10000,16,32,[500],500,1200,1024)
        overflow=cost_score(7,10000,16,32,[500],1200,1400,1024)
        self.assertLess(base['score'],more['score'])
        self.assertLess(base['score'],uncertain['score'])
        self.assertLess(uncertain['score'],overflow['score'])
        self.assertTrue(uncertain['upper_overflow'])
        self.assertFalse(uncertain['point_overflow'])
        self.assertTrue(overflow['point_overflow'])

    def test_ranking_excludes_invalid_and_incomplete(self):
        def row(bits,m,score,valid=True):
            return dict(bits=bits,refinements=3,m=m,valid=valid,score=score,
                        initial_nonseed=10,terminal_nonseed=1,union_estimate=32,
                        union_upper=64,capacity=192,point_overflow=False,upper_overflow=False,
                        seed_slack=0,missing_required_rows=0,interval_bad_rows=0)
        rows=[row(5,1,.1),row(5,16,.1,False),row(6,1,.2),row(6,16,.3),row(7,1,.05)]
        summary,ranking=rank_rows(rows,[1,16])
        self.assertEqual(ranking['best']['bits'],6)
        self.assertEqual(ranking['best_by_shape']['1']['bits'],7)
        self.assertEqual(len(ranking['ranked']),1)
        self.assertEqual(len(summary),5)

    def test_depth_arguments(self):
        self.assertEqual(head_variant(1,7,refinements=1),'progressive_int7_one_residual')
        self.assertEqual(head_variant(1,6,refinements=2),'progressive_int6_two_residuals')
        self.assertEqual(head_variant(1,5,refinements=3),'progressive_int5')
        self.assertEqual(benchmark_args(8,0),['--split-int8-high-bits','8'])
        self.assertEqual(benchmark_args(7,2),['--progressive-base-bits','7','--progressive-refinements','2'])
        for kw in (dict(tp=2,refinements=2),dict(tp=1,refinements=1,speculative=True),
                   dict(tp=1,refinements=2,split_bits=8),dict(tp=1,refinements=0)):
            with self.subTest(kw=kw),self.assertRaises(ValueError):head_variant(**kw)

    def test_native_variant_parser(self):
        from lighthead.core.variant.spec import parse_variant
        from lighthead.quantization.ablation import QuantizationOptions,split_variant
        for b in (5,6,7):
            for depth in (1,2,3):
                name=head_variant(1,b,refinements=depth)
                self.assertEqual(QuantizationOptions(base_bits=b).variant(depth),name)
                self.assertEqual(split_variant(name)[1].base_bits,b)
                bits,method,_,_,policy,*_=parse_variant(name)
                self.assertEqual((bits,method,policy),(b,f'residual{depth}','fixed' if depth==1 else 'fused'))
