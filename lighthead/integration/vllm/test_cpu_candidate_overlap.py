import unittest
from .candidate_overlap import summarize,format_line,collect
from lighthead.research.spec_overlap_report import report


class CandidateOverlapTests(unittest.TestCase):
    def test_same_request_only_and_position_order(self):
        t=summarize([9,4,9,9,4,3],[2,0,0,1,1,0],[2,2,2,2,2,2],
                    [[2,3],[1,2],[1,2],[1,3],[1,2],[1,2]],[0]*6,10)
        self.assertEqual(t['groups'],2)
        self.assertEqual(t['rows'],5)
        self.assertEqual(t['occurrences'],10)
        self.assertEqual(t['unique'],5)
        self.assertEqual(t['adjacent_pairs'],3)
        self.assertEqual(t['adjacent_intersection'],4)
        self.assertEqual(t['adjacent_union'],8)
        self.assertIn('ideal_reuse_pct=50.00',format_line(128,'initial',1,t))

    def test_bad_duplicate_overflow_and_positions_exclude_whole_groups(self):
        t=summarize([1,1,2,2,3,3,4,4,5,5],[0,1,0,1,0,1,0,2,0,1],
                    [1,1,2,1,3,1,1,1,1,1],
                    [[1],[2],[1,1],[2],[1,2,3],[2],[1],[2],[1],[2]],
                    [0,1,0,0,0,0,0,0,0,0],10,cap=2)
        self.assertEqual(t['excluded_groups'],4)
        self.assertEqual(t['groups'],1)
        self.assertEqual(t['rows'],2)
        for reason in ('excluded_bad','excluded_ids','excluded_count','excluded_position'):
            self.assertEqual(t[reason],1)

    def test_collect_uses_screen_validity_not_rescue_flags(self):
        from types import SimpleNamespace
        class Tensor(list):
            def __getitem__(self,key):
                if isinstance(key,tuple):
                    rows,cols=key
                    return Tensor([row[cols] for row in super().__getitem__(rows)])
                val=super().__getitem__(key)
                return Tensor(val) if isinstance(key,slice) else val
            def tolist(self):return list(self)
        batch=SimpleNamespace(expanded_idx_mapping=Tensor([5,5]),
                              expanded_local_pos=Tensor([0,1]))
        state=dict(bad=Tensor([1,1]),overlap_screen_bad=Tensor([0,0]),
                   initial=Tensor([2,2]),initial_ids=Tensor([[1,2],[2,3]]),
                   terminal=Tensor([1,1]),terminal_ids=Tensor([[2],[2]]))
        result=collect(state,batch,2,10)
        self.assertEqual(result['initial']['groups'],1)
        self.assertEqual(result['initial']['unique'],3)
        self.assertEqual(result['terminal']['unique'],1)
        del state['overlap_screen_bad']
        self.assertEqual(collect(state,batch,2,10),{})

    def test_seed_quality_uses_valid_row_denominator(self):
        log='[LightHead] spec timing target Q=128 samples=8 mean_M=100.0 mismatches=0 seed_r2_valid_rows=90.0 seed_r2_overlap_sum=81.0 seed_r2_gap_sum=9.0 seed_r2_worse_rows=18.0 seed_bound_sum=810.0 seed_bound_valid_rows=90.0'
        d,md=report(log)
        row=d['seed_quality'][0]
        self.assertEqual(row['valid_rows'],720)
        self.assertEqual(row['overlap'],90.)
        self.assertEqual(row['raw_kth_gap'],.1)
        self.assertEqual(row['worse'],20.)
        self.assertIn('Actual certified seed cutoff',md)
        self.assertIn('Native full-head raw logit proxy',md)

    def test_report_latest_cumulative_and_missing_data(self):
        t=summarize([1,1],[0,1],[2,2],[[1,2],[2,3]],[0,0],10)
        log='\n'.join(['[LightHead] spec timing target Q=128 samples=1 mean_M=120.0 mismatches=0 refine_us=350.0 dense_failed_rows=6.0 dense_computed_rows=8.0 dense_q8_pct=100.0 seed_select_us=83.0 tiled_seed_active=1.0',
                       format_line(128,'initial',1,t),format_line(128,'initial',2,{k:v*2 for k,v in t.items()})])
        d,md=report(log)
        self.assertEqual(d['overlap'][0]['groups'],2)
        self.assertEqual(d['overlap'][0]['ideal_reuse_pct'],25.)
        self.assertIn('350.00',md)
        self.assertIn('Q8 step %',md)
        self.assertIn('Seed stage breakdown',md)
        self.assertIn('83.00',md)
        self.assertEqual(len(d['overlap']),1)


if __name__=='__main__':unittest.main()
