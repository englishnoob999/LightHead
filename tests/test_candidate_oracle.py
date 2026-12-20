"""Candidate-oracle report and exact union accounting."""
import importlib.util
import unittest

from lighthead.integration.vllm.candidate_oracle import ORACLE_METRICS
from lighthead.research.tp1_profile_report import candidate_oracle_rows


class OracleReport(unittest.TestCase):
    def test_only_observed_oracle_groups(self):
        fields=('c','m','capture_m','route','samples','actual_rows','packed_union_count',
                'candidate_initial_mean_count','candidate_terminal_mean_count',
                'candidate_retained_mean_count')+ORACLE_METRICS
        row=dict.fromkeys(fields,0)
        row.update(mode='speed',route='stock_head_reject',oracle_capacity_count_samples=3)
        actual=candidate_oracle_rows([row,dict(row,mode='stock'),dict(row,oracle_capacity_count_samples=0)])
        self.assertEqual(len(actual),1)
        self.assertEqual(set(actual[0]),set(fields))


@unittest.skipUnless(importlib.util.find_spec('torch'),'torch not installed')
class OracleCounts(unittest.TestCase):
    def test_exact_union_breakdown(self):
        import torch
        from types import SimpleNamespace
        from lighthead.integration.vllm.candidate_oracle import compare
        raw=torch.tensor([[2.25,2.,1.75,1.5,1.]],dtype=torch.float16)
        state=dict(seed=torch.tensor([[1,4]]),seed_lower=torch.tensor([[1.75,.75]]),
                   threshold=torch.tensor([1.5]),
                   mask=torch.tensor([[True,False,True,True,True]]))
        z=compare(raw,state,1,SimpleNamespace(transform=torch.floor))
        for k,v in dict(raw_topk_union_count=1,capped_topk_union_count=2,
                         raw_topk_plus_seed_union_count=3,capped_topk_plus_seed_union_count=3,
                         seed_exact_raw_union_count=3,seed_lower_raw_union_count=4,
                         widened_raw_union_count=5,missing_required_rows_count=1,
                         seed_slack_mean=.25,certificate_slack_mean=.25,softcap_slack_mean=.25,
                         threshold_violation_rows_count=0,skipped_count=0).items():
            self.assertEqual(z['oracle_'+k],v)


if __name__=='__main__':
    unittest.main()
