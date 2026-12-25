import unittest
from .spec_uncertain_candidates import summarize,point_certified
from lighthead.research.spec_overlap_report import report


class SpecUncertainCandidatesTest(unittest.TestCase):
    def test_complete_packet_strict_cutoff_and_distinct_union(self):
        keys=[[1,2,3,4,5],[2,6,7],[8],[1]]
        lo=[[9.,8.,7.,1.,6.],[5.,4.,3.],[0.],[1.]]
        hi=[[9.,8.5,8.,2.,6.],[5.5,4.,3.],[1.],[1.]]
        meta=[[1,5],[1,3],[0,1],[1,1]]
        r=summarize(keys,lo,hi,meta,[2,1,1,1],[True,True,True,False],
                  [True,True,True,False],10)
        self.assertEqual(r['unc_pending_rows'],3)
        self.assertEqual(r['unc_complete_rows'],2)
        self.assertEqual(r['unc_ineligible_union_rows'],1)
        self.assertEqual(r['unc_total_candidates'],8)
        self.assertEqual(r['unc_potential_candidates'],4)
        self.assertEqual(r['unc_ambiguous_candidates'],3)
        self.assertEqual(r['unc_full_union_ids'],7)
        self.assertEqual(r['unc_ambiguous_union_ids'],2)

    def test_unproven_values_and_bad_packet(self):
        self.assertFalse(point_certified(0.,0.))
        self.assertFalse(point_certified(1.0001,1.0001))
        self.assertFalse(point_certified(1.,1.0001))
        self.assertFalse(point_certified(float('inf'),float('inf')))
        self.assertTrue(point_certified(1.,1.))
        r=summarize([[1,1]],[[2.,1.]],[[2.,1.]],[[1,2]],[1],[True],[True],10)
        self.assertEqual(r['unc_ineligible_union_rows'],1)
        self.assertEqual(r['unc_full_union_ids'],0)

    def test_report_not_counting_absent_diagnostic(self):
        d,_=report('[LightHead] spec timing target Q=128 samples=8 mean_M=100.0 mismatches=0')
        self.assertFalse(d['uncertain_candidates'])
        d,md=report('[LightHead] spec timing target Q=128 samples=8 mean_M=100.0 mismatches=0 '
            'unc_rows=100 unc_pending_rows=20 unc_union_rows=18 unc_complete_rows=15 '
            'unc_ineligible_union_rows=3 unc_no_ambiguous_rows=0 unc_total_candidates=450 '
            'unc_potential_candidates=300 unc_ambiguous_candidates=30 unc_max_per_row=5 '
            'unc_full_union_ids=300 unc_ambiguous_union_ids=24')
        self.assertEqual(d['uncertain_candidates'][0]['ambiguous_per_row'],2.)
        self.assertEqual(d['uncertain_candidates'][0]['reduction_pct'],92.)
        self.assertIn('candidate-level Native rescue opportunity',md)


if __name__=='__main__':unittest.main()
