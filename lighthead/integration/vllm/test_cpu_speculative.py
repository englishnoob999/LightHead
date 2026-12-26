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
    def test_mapped_draft_padding_contract(self):
        from lighthead.integration.vllm.mapped_draft import mapped_draft_layout_issue
        physical=50048;logical=50000;hidden=2560
        lm=NS(weight=NS(shape=(physical,hidden)),tp_size=1,
              num_added_embeddings=0,org_vocab_size_padded=physical,
              num_embeddings_per_partition=physical,
              shard_indices=NS(org_vocab_start_index=0,org_vocab_end_index=logical,
                               num_org_vocab_padding=physical-logical))
        self.assertIsNone(mapped_draft_layout_issue(lm,logical,hidden))
        for name,value in (('org_vocab_start_index',1),('org_vocab_end_index',logical+1),
                           ('num_org_vocab_padding',0)):
            with patch.object(lm.shard_indices,name,value):
                self.assertIsNotNone(mapped_draft_layout_issue(lm,logical,hidden))
        with patch.object(lm,'num_added_embeddings',1):
            self.assertIsNotNone(mapped_draft_layout_issue(lm,logical,hidden))
        with patch.object(lm.weight,'shape',(logical-1,hidden)):
            self.assertIsNotNone(mapped_draft_layout_issue(lm,logical,hidden))

    def test_mtp_target_opt_in_requires_one_hot_native_contract(self):
        from lighthead.integration.vllm.speculative import experimental_mtp_target,target_configuration_issue
        class Reject:pass
        spec=NS(method='mtp',draft_sample_method='greedy',rejection_sample_method='standard',enable_adaptive_verification=False)
        runner=NS(speculator=NS(draft_logits=None),rejection_sampler=Reject(),batch_sharder=None)
        with patch.dict(os.environ,{},clear=True):
            self.assertFalse(experimental_mtp_target(spec))
            self.assertIsNotNone(target_configuration_issue(runner,spec,Reject))
        with patch.dict(os.environ,{'LIGHTHEAD_EXPERIMENTAL_MTP_TARGET':'1'},clear=True):
            for method in ('mtp','qwen4_exp_mtp','qwen3_5_mtp'):
                spec.method=method
                self.assertTrue(experimental_mtp_target(spec))
                self.assertIsNone(target_configuration_issue(runner,spec,Reject))
                self.assertFalse(draft_enabled(spec,tp=2))
            runner.speculator.draft_logits=object()
            self.assertIsNotNone(target_configuration_issue(runner,spec,Reject))
            runner.speculator.draft_logits=None
            spec.enable_adaptive_verification=True
            self.assertIsNotNone(target_configuration_issue(runner,spec,Reject))

    def test_performance_compatibility_includes_speculative_not_ordinary_features(self):
        from lighthead.integration.runtime_compat import performance_compatibility,relaxed_runtime,version_issue
        cfg=dict(public_startup=True,execution_mode='performance',mode='speed',speculative_runtime=True)
        self.assertTrue(performance_compatibility(cfg))
        self.assertFalse(relaxed_runtime(cfg))
        self.assertIsNone(version_issue('0.35.0',relaxed=performance_compatibility(cfg)))
        for override in (dict(execution_mode='strict'),dict(dev_full_audit=True),dict(public_startup=False)):
            self.assertFalse(performance_compatibility(dict(cfg,**override)))

    def test_speculative_registration_reaches_worker_on_035(self):
        import sys
        from types import ModuleType
        from unittest.mock import Mock
        from lighthead.integration import public_runtime as pr
        class Runner:
            speculative_config=NS(num_speculative_tokens=3)
            model_config=NS(dtype='float16')
            vllm_config=NS(get_decode_cudagraph_query_lens=lambda width:{width:16})
            def load_model(self):return 'loaded'
        vllm=ModuleType('vllm');vllm.__version__='0.35.0'
        dist=ModuleType('vllm.distributed');dist.get_tensor_model_parallel_world_size=lambda:1;dist.get_pp_group=lambda:NS(world_size=1)
        mr=ModuleType('vllm.v1.worker.gpu.model_runner');mr.GPUModelRunner=Runner
        sampler=ModuleType('vllm.v1.worker.gpu.sample.sampler');sampler.Sampler=type('Sampler',(),{})
        hook=Mock()
        modules={'vllm':vllm,'vllm.distributed':dist,'vllm.v1.worker.gpu.model_runner':mr,'vllm.v1.worker.gpu.sample.sampler':sampler,'lighthead.integration.bootstrap.plugin':NS(install=Mock()),'lighthead.integration.vllm.live':NS(install=hook)}
        with patch.dict(sys.modules,modules),patch.dict(os.environ,{'USE_LIGHTHEAD':'1'},clear=True),patch.object(pr,'_registered',False),patch('lighthead.integration.runtime_compat.runner_api_issue',return_value=None),patch.object(pr,'eligible_runner',return_value=(None,16)) as eligible,patch.object(pr,'options',return_value={'public_startup':True,'batch_sizes':[1,4,16,64],'variant':'progressive_int5'}) as options:
            pr.register()
            self.assertEqual(Runner().load_model(),'loaded')
            options.assert_called_once_with(1,decode_widths={1:16,4:16})
            self.assertTrue(eligible.call_args.kwargs['layout_performance'])
            self.assertFalse(eligible.call_args.kwargs['performance'])
            self.assertTrue(hook.call_args.args[0]['speculative_runtime'])

    def test_speculative_model_state_accepts_inherited_hybrid_projection_only(self):
        import sys
        from lighthead.integration.vllm.contract import model_state_ok
        class Default:
            num_new_sampled_tokens_per_step=1
            def compute_sample_logits(self,x):return x
        class Hybrid(Default):pass
        class Override(Default):
            def compute_sample_logits(self,x):return -x
        class MultiBonus(Default):
            num_new_sampled_tokens_per_step=2
        with patch.dict(sys.modules,{'vllm.v1.worker.gpu.model_states.default':NS(DefaultModelState=Default)}):
            hf=NS(model_type='qwen3_5')
            self.assertTrue(model_state_ok(Default(),hf,speculative=True))
            self.assertTrue(model_state_ok(Hybrid(),hf,speculative=True))
            self.assertFalse(model_state_ok(Override(),hf,speculative=True))
            self.assertFalse(model_state_ok(MultiBonus(),hf,speculative=True))
            self.assertFalse(model_state_ok(NS(compute_sample_logits=lambda x:x),hf,speculative=True))

    def test_draft_api_and_specific_rejection_reasons(self):
        from lighthead.integration.vllm.speculative import draft_configuration_issue
        class Eagle:
            draft_logits=None;draft_watermarker=None;use_local_argmax_reduction=False;acceptance_estimator=None
            def propose(self,*args,dummy_run=False,is_profile=False,**kwargs):pass
            def sample_draft(self,hidden_states,sample_src_positions,idx_mapping,temperature,seeds,draft_step,draft_logits,spec_step_idx=0,num_steps=1):pass
        d=Eagle()
        self.assertIsNone(draft_configuration_issue(d,Eagle))
        d.draft_logits=object()
        self.assertIn('probabilistic',draft_configuration_issue(d,Eagle))
        d.draft_logits=None
        with patch.object(Eagle,'sample_draft',lambda self,wrong:None):
            self.assertIn('API changed',draft_configuration_issue(d,Eagle))

    def test_target_api_checks_installed_call_contract(self):
        import sys
        from lighthead.integration.vllm.speculative import speculative_api_issue
        def gather(a,b,c,d,e,f):return None
        class RejectionSampler:
            def __call__(self,logits,input_batch,draft_logits=None):pass
        def sampled(a,b,c,d,e):return None
        class SamplerOutput:
            def __init__(self,sampled_token_ids,logprobs_tensors,num_nans,num_sampled,num_rejected,sampling_mask_tensors=None):pass
        reject=NS(gather_draft_sampled=gather,RejectionSampler=RejectionSampler)
        modules={'vllm.v1.worker.gpu.spec_decode.rejection_sampler':reject,'vllm.v1.worker.gpu.input_batch':NS(get_num_sampled_and_rejected=sampled),'vllm.v1.worker.gpu.sample.output':NS(SamplerOutput=SamplerOutput)}
        with patch.dict(sys.modules,modules):
            self.assertIsNone(speculative_api_issue())
            reject.gather_draft_sampled=lambda a,b:None
            self.assertIn('incompatible',speculative_api_issue())

    def test_bypass_reason_logged_once_and_counted_in_rows(self):
        from lighthead.integration.vllm.speculative import log_spec_bypass
        counts={}
        with patch('builtins.print') as emit:
            log_spec_bypass(counts,'target',24,'unqualified M')
            log_spec_bypass(counts,'target',24,'unqualified M')
            emit.assert_called_once()
        self.assertEqual(counts['lighthead_speculative_target_bypass_rows'],48)
        self.assertEqual(counts['lighthead_speculative_target_m24_bypass:unqualified M'],2)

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
        from lighthead.integration.vllm.speculative import verification_issue
        self.assertEqual(verification_issue(runner,sampler,batch,None,4,{3}),'unqualified M')
        self.assertTrue(verification_allowed(runner,sampler,batch,None,4,{8},dispatch={4:8}))
        self.assertFalse(verification_allowed(runner,sampler,batch,None,4,{8},dispatch={3:8}))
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

    def test_padding_admits_only_independently_checked_mappings(self):
        from lighthead.integration.vllm.speculative import qualify_speculative_dispatch
        from unittest.mock import Mock
        paths = {2: NS(m=2), 4: NS(m=4), 8: NS(m=8)}
        probe = Mock(side_effect=lambda m, p: (m,p.m) in {(1,2),(3,4),(6,8)})
        self.assertEqual(qualify_speculative_dispatch(paths, padding=True, probe=probe),
                         {1:2,2:2,3:4,4:4,6:8,8:8})
        self.assertEqual([call.args[0] for call in probe.call_args_list], [1,3,5,6,7])
        probe.reset_mock()
        self.assertEqual(qualify_speculative_dispatch(paths, padding=False, probe=probe), {2:2,4:4,8:8})
        probe.assert_not_called()
        with self.assertRaisesRegex(ValueError, 'actual-M qualification'):
            qualify_speculative_dispatch(paths, padding=True)
        projection=GreedyProjection(paths,None,{},'target',dispatch={1:2,2:2,4:4,8:8})
        self.assertNotIn(3,projection.dispatch)
        self.assertNotIn(9,projection.dispatch)

    def test_speculative_padding_replicates_real_row_and_checks_native_bits(self):
        try:import torch
        except ImportError:self.skipTest('requires CPU torch')
        from lighthead.integration.vllm.speculative import stage_speculative_input, padded_projection_matches
        real=torch.tensor([[2.,3.],[8.,9.]],dtype=torch.float16)
        padded=torch.full((4,2),float('nan'),dtype=torch.float16)
        stage_speculative_input(padded,real)
        self.assertEqual(padded.tolist(), [[2.,3.],[8.,9.],[2.,3.],[2.,3.]])
        self.assertTrue(padded_projection_matches(lambda x:x.clone(),real,padded))
        def same_winner_different_bits(x):return x + (0.125 if x.shape[0]==4 else 0.)
        self.assertFalse(padded_projection_matches(same_winner_different_bits,real,padded))
        stage_speculative_input(padded,torch.ones_like(padded))
        self.assertTrue(bool((padded==1).all()))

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
        with patch.dict(os.environ, {},clear=True):
            self.assertFalse(draft_enabled(spec))
            self.assertTrue(draft_enabled(spec,tp=2))
            with patch.object(spec,"draft_sample_method","probabilistic"):
                self.assertFalse(draft_enabled(spec,tp=2))
        with patch.dict(os.environ, {"LIGHTHEAD_SPEC_DRAFT": "0"}):
            self.assertFalse(draft_enabled(spec))
            self.assertFalse(draft_enabled(spec,tp=2))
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
