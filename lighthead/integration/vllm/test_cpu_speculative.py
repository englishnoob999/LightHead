"""CPU regression checks for speculative routing and projection scope."""
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from lighthead.integration.vllm.speculative import (
    GreedyProjection,
    draft_enabled,
    row_fallback_enabled,
    valid_draft_targets,
    verification_allowed,
)
from lighthead.sampling.policy import serving_rows


class Flags(list):
    def __getitem__(self, index):
        if isinstance(index, list):
            return Flags([self[i] for i in index])
        return super().__getitem__(index)

    def any(self):
        return any(self)

    def all(self):
        return all(self)

    def __eq__(self, scalar):
        return Flags(value == scalar for value in self)

    def __ne__(self, scalar):
        return Flags(value != scalar for value in self)


class SpeculativeTests(unittest.TestCase):
    def test_target_graph_shapes_follow_speculative_decode_widths(self):
        from lighthead.integration.shape_policy import shapes
        from lighthead.integration.public_runtime import capacities, options
        from lighthead.integration.tensor_parallel.speculative import target_capacities
        from tempfile import TemporaryDirectory

        self.assertEqual(shapes(128, decode_widths={1: 32, 4: 32}),
                         [*range(1, 17), 32, 64, 128])
        self.assertEqual(shapes(32, decode_widths={1: 32, 2: 16, 4: 4}),
                         [*range(1, 17), 32])
        self.assertEqual(shapes(96, decode_widths={1: 32, 4: 32})[-2:], [64, 96])
        with TemporaryDirectory() as directory:
            env = {'LIGHTHEAD_CACHE_DIR': directory, 'USERPROFILE': directory}
            widths = {1: 32, 4: 32}
            with patch.dict(os.environ, env, clear=True):
                self.assertEqual(options(1)['batch_sizes'], list(range(1, 17)))
                self.assertEqual(options(1, decode_widths=widths)['batch_sizes'][-1], 128)
                config = options(2, decode_widths=widths)
                self.assertEqual(target_capacities(config, 8192)[128], ([4096], 4096))
                os.environ['LIGHTHEAD_MAX_M'] = '64'
                os.environ['LIGHTHEAD_BATCH_SIZES'] = '16,48,64,128'
                self.assertEqual(options(1, decode_widths=widths)['batch_sizes'], [16, 48, 64])
            with patch.dict(os.environ, {**env, 'LIGHTHEAD_SEED_COUNT': '64'}, clear=True):
                self.assertEqual(options(1, decode_widths=widths)['batch_sizes'][-1], 64)
            with patch.dict(os.environ, {**env, 'LIGHTHEAD_MAX_M': '512',
                                         'LIGHTHEAD_BATCH_SIZES': '128,256,512'}, clear=True):
                large = options(2, decode_widths={1: 128, 4: 128})
                self.assertEqual(large['batch_sizes'], [128, 256, 512])
                self.assertEqual(target_capacities(large, 8192)[512], ([4096], 4096))
                self.assertNotIn(512, target_capacities(large, 4095))
                with self.assertRaises(ValueError):
                    options(1, decode_widths={1: 128, 4: 128})
        self.assertEqual(capacities(128, 32, 1, 1, speculative=True), ([4096], 4096))
        with self.assertRaises(ValueError):
            capacities(128, 32, 1, 1)

    def test_sharded_target_range_and_capacities(self):
        from lighthead.integration.tensor_parallel.speculative import shard_range, target_capacities
        from lighthead.integration.vllm.contract import validate_config

        self.assertEqual([shard_range(896, 320, 3, rank) for rank in range(3)],
                         [(0, 320), (320, 640), (640, 896)])
        with self.assertRaises(ValueError):
            shard_range(640, 320, 3, 2)
        model = dict(model_type='llama', vocab_size=4097, hidden_size=768)
        with self.assertRaises(ValueError):
            validate_config(model)
        self.assertEqual(validate_config(model, require_vocab_alignment=False), (4097, 768))
        cfg = dict(batch_sizes=[1, 2, 8, 16], seed_count=32, sampler={'k': 20})
        self.assertEqual(target_capacities(cfg, 300),
                         {1: ([64, 300], 300), 2: ([64, 300], 300), 8: ([256, 300], 300)})

    def test_tp2_target_config_uses_original_unsharded_standard_sampler(self):
        from lighthead.integration.tensor_parallel.speculative import target_supported

        class RejectionSampler:
            pass

        runner = NS(rejection_sampler=RejectionSampler(), batch_sharder=None)
        spec = NS(rejection_sample_method='standard', enable_adaptive_verification=False)
        self.assertTrue(target_supported(runner, spec, RejectionSampler))
        self.assertFalse(target_supported(runner, None, RejectionSampler))
        for owner, field, value in (
            (runner, 'batch_sharder', object()), (runner, 'rejection_sampler', object()),
            (spec, 'rejection_sample_method', 'block'), (spec, 'enable_adaptive_verification', True),
        ):
            with self.subTest(field=field), patch.object(owner, field, value):
                self.assertFalse(target_supported(runner, spec, RejectionSampler))

    def test_target_keeps_full_logits_for_unqualified_requests(self):
        runner = NS(batch_sharder=None, rejection_sampler=NS(watermark_key=None),
                    speculator=NS(draft_logits=None))
        sampler = NS(compute_nans=False, return_sampling_mask=False,
                     trace_replay_state=None, needs_logits_processing=Flags([False, False]),
                     may_mask_logits=Flags([False, False]),
                     get_logprobs_dims=lambda _: None,
                     sampling_states=NS(temperature=NS(np=Flags([0.0, 0.0])),
                                        top_p=NS(np=Flags([1.0, 1.0])),
                                        top_k=NS(np=Flags([32, 32])), vocab_size=32))
        batch = NS(num_reqs=2, num_draft_tokens=2, has_prefill=True,
                   num_tokens=1027,
                   logits_indices=NS(numel=lambda: 4), idx_mapping_np=[0, 1])

        self.assertTrue(verification_allowed(runner, sampler, batch, None, serving_rows(batch), {4}))
        self.assertFalse(verification_allowed(runner, sampler, batch, object(), 4, {4}))
        self.assertFalse(verification_allowed(runner, sampler, batch, None, 4, {3}))
        for obj, field, value in (
            (batch, "num_draft_tokens", 0),
            (sampler, "return_sampling_mask", True),
            (sampler, "needs_logits_processing", Flags([False, True])),
            (sampler, "get_logprobs_dims", lambda _: (1, 0)),
            (sampler.sampling_states.temperature, "np", Flags([0.0, 0.7])),
        ):
            with self.subTest(field=field), patch.object(obj, field, value):
                self.assertFalse(verification_allowed(runner, sampler, batch, None, 4, {4}))

        # The first sampling step of a speculative request has no proposals.
        batch.num_draft_tokens = 0
        batch.logits_indices.numel = lambda: 2
        self.assertTrue(verification_allowed(runner, sampler, batch, None, serving_rows(batch), {2}))
        sampler.sampling_states.top_p.np[0] = 0.1
        self.assertFalse(verification_allowed(runner, sampler, batch, None, 2, {2}))

    def test_draft_projection_scope_restores_state_on_exception(self):
        projection = GreedyProjection({}, None, {}, "draft")
        self.assertFalse(projection.in_sample.get())
        with self.assertRaisesRegex(RuntimeError, "sample failed"):
            with projection.for_sample():
                self.assertTrue(projection.in_sample.get())
                raise RuntimeError("sample failed")
        self.assertFalse(projection.in_sample.get())

    def test_row_fallback_is_opt_in_and_disabled_in_accuracy_worker(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from lighthead.research.serving_eval import worker

        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(row_fallback_enabled())
            os.environ["LIGHTHEAD_ROW_FALLBACK"] = "1"
            self.assertTrue(row_fallback_enabled())
            with TemporaryDirectory() as directory:
                config = Path(directory) / "config.json"
                config.write_text(json.dumps({
                    "root": directory, "mode": "speed", "verification": True,
                    "batch_invariant": True,
                    "settings": {"tp": 1, "max_m": 4, "sample_k": 1,
                                 "seed_count": 32, "top_p": 1.0, "temperature": 0.0},
                }), encoding="utf-8")
                # The invalid legacy flag stops the worker before CUDA starts.
                with self.assertRaisesRegex(ValueError, "removed diagnostic"):
                    worker(config)
            self.assertEqual(os.environ["LIGHTHEAD_ROW_FALLBACK"], "0")
            self.assertFalse(row_fallback_enabled())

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
            with patch.object(spec, "rejection_sample_method", "block"):
                self.assertTrue(draft_enabled(spec))
            for field, value in (
                ("method", "mtp"), ("draft_sample_method", "probabilistic"),
                ("use_local_argmax_reduction", True),
            ):
                with self.subTest(field=field), patch.object(spec, field, value):
                    self.assertFalse(draft_enabled(spec))


if __name__ == "__main__":
    unittest.main()
