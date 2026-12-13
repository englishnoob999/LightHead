"""CPU regression checks for speculative routing and projection scope."""
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from lighthead.integration.vllm.speculative import (
    GreedyProjection,
    draft_enabled,
    valid_draft_targets,
    verification_allowed,
)
from lighthead.sampling.policy import Policy


class Flags(list):
    def __getitem__(self, index):
        if isinstance(index, list):
            return Flags([self[i] for i in index])
        return super().__getitem__(index)

    def any(self):
        return any(self)


class SpeculativeTests(unittest.TestCase):
    def test_scheduling_counts_logits_rows(self):
        params = NS(top_k=-1, top_p=1.0, temperature=0.0, min_p=0,
                    repetition_penalty=1, frequency_penalty=0, presence_penalty=0,
                    min_tokens=0, logprobs=None, prompt_logprobs=None, n=1)
        policy = Policy(20, 0.95, 0.6, dynamic=True)
        new = [NS(req_id=rid, prompt_token_ids=[1, 2], sampling_params=params)
               for rid in ("a", "b")]
        scheduler = NS(finished_req_ids=[], scheduled_new_reqs=new,
                       scheduled_cached_reqs=NS(), num_scheduled_tokens={"a": 2, "b": 2},
                       scheduled_spec_decode_tokens={})
        self.assertEqual(policy.update(scheduler, verification=True), 0)

        scheduler.scheduled_new_reqs = []
        scheduler.scheduled_cached_reqs = NS(req_ids=["a", "b"],
                                             num_computed_tokens=[2, 3],
                                             num_output_tokens=[0, 1])
        scheduler.num_scheduled_tokens = {"a": 3, "b": 1}
        scheduler.scheduled_spec_decode_tokens = {"a": [5, 6]}
        self.assertEqual(policy.update(scheduler, verification=True), 4)
        self.assertEqual(policy.update(scheduler), 0)

        scheduler.scheduled_cached_reqs.num_computed_tokens[0] = 1
        self.assertEqual(policy.update(scheduler, verification=True), 0)
        scheduler.scheduled_cached_reqs.num_computed_tokens[0] = 2
        scheduler.num_scheduled_tokens["a"] = 4
        self.assertEqual(policy.update(scheduler, verification=True), 0)

    def test_target_keeps_full_logits_for_unqualified_requests(self):
        runner = NS(batch_sharder=None)
        sampler = NS(compute_nans=False, return_sampling_mask=False,
                     trace_replay_state=None, needs_logits_processing=Flags([False, False]),
                     get_logprobs_dims=lambda _: None,
                     sampling_states=NS(temperature=NS(np=[0.0, 0.0])))
        batch = NS(num_reqs=2, num_draft_tokens=2, has_prefill=False,
                   logits_indices=NS(numel=lambda: 4), idx_mapping_np=[0, 1])

        self.assertTrue(verification_allowed(runner, sampler, batch, None, 4, {4}))
        self.assertFalse(verification_allowed(runner, sampler, batch, object(), 4, {4}))
        self.assertFalse(verification_allowed(runner, sampler, batch, None, 4, {3}))
        for obj, field, value in (
            (batch, "has_prefill", True),
            (batch, "num_draft_tokens", 0),
            (sampler, "return_sampling_mask", True),
            (sampler, "needs_logits_processing", Flags([False, True])),
            (sampler, "get_logprobs_dims", lambda _: (1, 0)),
            (sampler.sampling_states.temperature, "np", [0.0, 0.7]),
        ):
            with self.subTest(field=field), patch.object(obj, field, value):
                self.assertFalse(verification_allowed(runner, sampler, batch, None, 4, {4}))

    def test_target_projection_scope_restores_stock_on_exception(self):
        projection = GreedyProjection({}, None, {}, "target")
        model_state = NS(compute_sample_logits=lambda _: "stock")
        projection.bind_target(model_state)
        with patch.object(projection, "project", return_value="sparse"):
            self.assertEqual(model_state.compute_sample_logits(None), "stock")
            with self.assertRaisesRegex(RuntimeError, "sample failed"):
                with projection.for_sample():
                    self.assertEqual(model_state.compute_sample_logits(None), "sparse")
                    raise RuntimeError("sample failed")
            self.assertEqual(model_state.compute_sample_logits(None), "stock")
        with patch.object(projection, "project", return_value=None), projection.for_sample():
            self.assertEqual(model_state.compute_sample_logits(None), "stock")

    def test_draft_mapping_requires_unique_in_range_target_ids(self):
        self.assertTrue(valid_draft_targets([9, 1, 5], 3, 10))
        self.assertFalse(valid_draft_targets([1, 1, 5], 3, 10))
        self.assertFalse(valid_draft_targets([1, 5, 10], 3, 10))
        self.assertFalse(valid_draft_targets([-1, 1, 5], 3, 10))
        self.assertFalse(valid_draft_targets([1, 5], 3, 10))

    def test_draft_requires_explicit_greedy_opt_in(self):
        spec = NS(method="draft_model", draft_sample_method="greedy",
                  rejection_sample_method="standard", enable_adaptive_verification=False,
                  use_local_argmax_reduction=False)
        with patch.dict(os.environ, {"LIGHTHEAD_SPEC_DRAFT": "0"}):
            self.assertFalse(draft_enabled(spec))
        with patch.dict(os.environ, {"LIGHTHEAD_SPEC_DRAFT": "1"}):
            self.assertTrue(draft_enabled(spec))
            with patch.object(spec, "method", "eagle3"):
                self.assertTrue(draft_enabled(spec))
            for field, value in (
                ("method", "mtp"), ("draft_sample_method", "probabilistic"),
                ("rejection_sample_method", "block"), ("enable_adaptive_verification", True),
                ("use_local_argmax_reduction", True),
            ):
                with self.subTest(field=field), patch.object(spec, field, value):
                    self.assertFalse(draft_enabled(spec))


if __name__ == "__main__":
    unittest.main()
