"""CPU tests for stochastic target routing; no Torch or CUDA dependency."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
from .spec_sampling import target_sampling_enabled,target_sampling_k,stochastic_request_issue,native_verify,distribution_mismatch_details


class LogitBiasState:
    use_logit_bias=[False,False]
class PenaltiesState:
    use_penalty=[False,False]
class BadWordsState:
    num_bad_words=NS(np=[0,0])


class TestStochasticTarget(unittest.TestCase):
    def setUp(self):
        st=NS(top_k=NS(np=[20,10]),top_p=NS(np=[.95,.9]),
            temperature=NS(np=[.6,.7]),min_p=NS(np=[0.,0.]))
        self.s=NS(sampling_states=st,logits_processors=[LogitBiasState(),PenaltiesState(),BadWordsState()],
                  thinking_budget_state=NS(enabled=False))
        self.r=NS(speculator=NS(draft_logits=None),masked_token_ids=None)
        self.b=NS(num_draft_tokens=6,idx_mapping_np=[0,1])

    def test_default_uses_stochastic_target(self):
        self.assertTrue(target_sampling_enabled({}))
        self.assertFalse(target_sampling_enabled({'LIGHTHEAD_SPEC_TARGET_SAMPLING':'greedy'}))
        self.assertEqual(target_sampling_k(32,{}),20)
        self.assertEqual(target_sampling_k(8,{}),8)
        with self.assertRaises(ValueError):target_sampling_k(8,{'LIGHTHEAD_SPEC_TARGET_TOP_K':'20'})

    def test_finite_topk_topp(self):
        self.assertIsNone(stochastic_request_issue(self.r,self.s,self.b,20))
        self.assertIsNotNone(stochastic_request_issue(self.r,self.s,self.b,16))

    def test_bf16_temperature_domain(self):
        self.assertIsNone(stochastic_request_issue(self.r,self.s,self.b,20,bounded_temperature=True))
        for t in (2.**-21,2.**21):
            self.s.sampling_states.temperature.np[0]=t
            self.assertEqual(stochastic_request_issue(self.r,self.s,self.b,20,bounded_temperature=True),
                             'BF16 temperature outside certified domain')
            self.assertIsNone(stochastic_request_issue(self.r,self.s,self.b,20))

    def test_unsupported_does_not_change_distribution(self):
        self.s.sampling_states.temperature.np[0]=0.
        self.assertIsNotNone(stochastic_request_issue(self.r,self.s,self.b,20))
        self.s.sampling_states.temperature.np[0]=.6
        self.s.sampling_states.min_p.np[0]=.1
        self.assertEqual(stochastic_request_issue(self.r,self.s,self.b,20),'min-p')
        self.s.sampling_states.min_p.np[0]=0
        self.s.logits_processors.append(object())
        self.assertEqual(stochastic_request_issue(self.r,self.s,self.b,20),'custom logits processors')

    def test_draft_distribution_and_masks(self):
        self.r.speculator.draft_logits=object()
        self.assertEqual(stochastic_request_issue(self.r,self.s,self.b,20),'probabilistic draft logits')
        self.r.speculator.draft_logits=None
        self.r.masked_token_ids=object()
        self.assertEqual(stochastic_request_issue(self.r,self.s,self.b,20),'model token mask')

    def test_distribution_mismatch_details(self):
        try:import torch
        except ImportError:self.skipTest("Torch not installed")
        inf=float('-inf')
        a=torch.tensor([[1.,2.,inf,3.],[inf,1.,inf,inf]])
        r=torch.tensor([[1.,2.5,4.,inf],[inf,1.,inf,inf]])
        raw_a=torch.tensor([[1.,2.,0.,3.],[0.,1.,0.,0.]])
        raw_r=torch.tensor([[1.,2.5,4.,3.],[0.,1.,0.,0.]])
        d=distribution_mismatch_details(a,r,raw_actual=raw_a,raw_reference=raw_r,
                                        compact_path=NS(spec_done=torch.tensor([True,False])))
        self.assertEqual((d['different_rows'],d['different_values']),(1,3))
        e=d['examples'][0]
        self.assertEqual((e['only_actual'],e['only_stock'],e['finite_value_differences']),(1,1,1))
        self.assertEqual(e['ids'],[1,2,3])
        self.assertEqual(e['stock_raw'],[2.5,4.,3.])
        self.assertTrue(e['compact_done'])

    def test_native_rng_and_acceptance_unchanged(self):
        vals=NS(num_sampled=object(),num_rejected=object())
        self.r.rejection_sampler=Mock(return_value=vals)
        logits=object()
        with patch.dict('os.environ',{'LIGHTHEAD_SPEC_TARGET_SHADOW':'0'}):
            self.assertEqual(native_verify(self.r,logits,self.b),(vals,vals.num_sampled,vals.num_rejected))
        self.r.rejection_sampler.assert_called_once_with(logits,self.b,None)

if __name__=='__main__':unittest.main()
