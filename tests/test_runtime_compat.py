"""Performance should qualify an actual compatible API, not a release name."""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from lighthead.integration import runtime_compat as rc
from lighthead.integration.public_runtime import VERIFICATION_ENV
from lighthead.integration.vllm.contract import model_class_issue, model_state_ok


class RuntimeCompatibility(unittest.TestCase):
    def test_version_policy(self):
        settings=dict(public_startup=True,execution_mode='performance',mode='speed')
        self.assertTrue(rc.relaxed_runtime(settings))
        for version in ('0.34.0','0.35.0','0.1.dev26393+gabc'):
            self.assertIsNone(rc.version_issue(version,relaxed=True))
        self.assertIsNotNone(rc.version_issue('0.35.0',relaxed=False))
        self.assertIsNone(rc.version_issue('0.34.0',relaxed=False))
        for change in ({'execution_mode':'strict'},{'mode':'audit'},
                       {'speculative_runtime':True},{'dev_full_audit':True},
                       {'public_startup':False}):
            self.assertFalse(rc.relaxed_runtime(dict(settings,**change)))

    def test_reference_path_skips_head_qualification(self):
        from lighthead.integration import public_runtime as runtime
        env=dict(VERIFICATION_ENV, USE_LIGHTHEAD='1',LIGHTHEAD_DEV_DIAGNOSTICS_DIR='test',
                 LIGHTHEAD_DEV_REFERENCE_ONLY='1',LIGHTHEAD_MODE='performance')
        with patch.dict(os.environ,env,clear=True), patch.dict(sys.modules,{'vllm':SimpleNamespace(__version__='0.1.dev26393')}), patch.object(runtime,'_registered',False),patch.object(rc,'install_stock_reference') as install:
            runtime.register()
            install.assert_called_once_with()
            self.assertTrue(runtime._registered)

    def test_stock_configuration_is_deferred_until_model_load(self):
        events=[]
        class Runner:
            def load_model(self, **kwargs):
                events.append(('model',kwargs))
                return 'loaded'
            def sample(self):return 'stock sample'

        sample=Runner.sample
        module='vllm.v1.worker.gpu.model_runner'
        with patch.dict(sys.modules,{module:SimpleNamespace(GPUModelRunner=Runner)}), \
             patch.object(rc,'_reference_hooked',False), \
             patch.object(rc,'configure_reference_sampler',side_effect=lambda:events.append('configure')) as configure:
            rc.install_stock_reference()
            rc.install_stock_reference()
            configure.assert_not_called()
            events.append('worker initialized')
            self.assertEqual(Runner().load_model(example=True),'loaded')
            self.assertIs(Runner.sample,sample)
            self.assertEqual(events,['worker initialized','configure',('model',{'example':True})])
            configure.assert_called_once_with()

    def test_reference_filter_reconfiguration_and_precision_record(self):
        calls=[]
        def native(logits,k,p,*,allow_cpu_sync):
            calls.append((logits,k,p,allow_cpu_sync))
            return logits

        sampler=SimpleNamespace()
        states=SimpleNamespace()
        fmod=SimpleNamespace(apply_top_k_top_p_pytorch=native)
        matmul=SimpleNamespace(allow_tf32=True,allow_fp16_reduced_precision_reduction=True,
                               allow_bf16_reduced_precision_reduction=True,allow_fp16_accumulation=True)
        torch=SimpleNamespace(backends=SimpleNamespace(cuda=SimpleNamespace(matmul=matmul)),
            get_float32_matmul_precision=lambda:'highest',
            are_deterministic_algorithms_enabled=lambda:False,
            is_deterministic_algorithms_warn_only_enabled=lambda:False)
        modules={'torch':torch,'vllm.v1.worker.gpu.sample':SimpleNamespace(sampler=sampler,states=states),
                 'vllm.v1.sample.ops':SimpleNamespace(topk_topp_sampler=fmod)}
        with patch.dict(sys.modules,modules),patch.object(rc,'_reference_at_model_load',None):
            rc.configure_reference_sampler()
            matmul.allow_fp16_reduced_precision_reduction=True
            rc.configure_reference_sampler()
            self.assertFalse(matmul.allow_fp16_reduced_precision_reduction)
            self.assertIs(sampler.apply_top_k_top_p,states.apply_top_k_top_p)
            self.assertIs(fmod.apply_top_k_top_p_pytorch,native)
            self.assertIs(fmod.apply_top_k_top_p,sampler.apply_top_k_top_p)
            self.assertEqual(fmod.apply_top_k_top_p('values',20,.95),'values')
            self.assertEqual(calls,[('values',20,.95,False)])
            observed=rc.ReferencePrecisionWorkerExtension().lighthead_reference_precision()
            self.assertEqual(observed['at_model_load'],observed['current'])
            self.assertTrue(rc.StockReferenceWorkerExtension().lighthead_stock_reference_ready()['reference_installed'])
            matmul.allow_tf32=True
            self.assertFalse(rc.reference_precision()['at_model_load']['tf32'])
            self.assertTrue(rc.reference_precision()['current']['tf32'])

    def test_precision_contract_rejects_drift_and_mixed_artifacts(self):
        from lighthead.research.serving_eval import check_reference_precision,compare_reference_precision
        precision=dict(tf32=False,fp16_reduced=False,bf16_reduced=False,fp16_accum=False,matmul_precision='highest')
        recorded=dict(at_model_load=precision,current=precision)
        check_reference_precision([recorded],1)
        with self.assertRaisesRegex(RuntimeError,'not configured'):
            check_reference_precision([None],1)
        with self.assertRaisesRegex(RuntimeError,'changed after model load'):
            check_reference_precision([dict(recorded,current=dict(precision,tf32=True))],1)
        compare_reference_precision({}, {})
        compare_reference_precision(dict(reference_precision=[recorded]),dict(reference_precision=[recorded]))
        with self.assertRaisesRegex(ValueError,'reference precision differ'):
            compare_reference_precision(dict(reference_precision=[recorded]),{})

    def test_reference_only_policy_and_accounting(self):
        cfg=dict(mode='stock',settings={})
        self.assertTrue(rc.reference_only_run(cfg,'performance'))
        self.assertFalse(rc.reference_only_run(cfg,'strict'))
        self.assertFalse(rc.reference_only_run(dict(cfg,mode='speed'),'performance'))
        self.assertTrue(rc.reference_only_run(dict(cfg,trace=True),'performance'))
        for flag in ('tp_profile','startup_diagnostics','audit_head'):
            self.assertFalse(rc.reference_only_run(dict(cfg,settings={flag:True}),'performance'))
        for tp in (1,2):
            d=rc.reference_diagnostics(tp,'performance','legacy')
            metas=[d['loaded']['lighthead_runtime']] if tp==1 else [r['meta'] for r in d]
            self.assertEqual(len(metas),tp)
            self.assertTrue(all(m['reference_only'] and not m['head_hook'] and not m['paths'] and not m['collective_graph_shapes'] for m in metas))

    def test_actual_model_head_layout(self):
        c=dict(model_type='qwen4_moe',architectures=['Qwen4MoeForConditionalGeneration'],
               text_config=dict(model_type='qwen4_moe_text',vocab_size=248320,hidden_size=2048))
        hf=SimpleNamespace(model_type=c['model_type'],to_dict=lambda:c)
        head=SimpleNamespace(lm_head=object(),logits_processor=object())
        model=SimpleNamespace(language_model=head)
        with patch('importlib.import_module',side_effect=ImportError('different vLLM layout')):
            self.assertIsNone(model_class_issue(model,hf,performance=True))
            self.assertIsNotNone(model_class_issue(model,hf))
        head.lm_head=None
        self.assertIn('missing LM head',model_class_issue(model,hf,performance=True))

    def test_registry_architecture_alias_at_all_runtime_gates(self):
        from lighthead.integration.public_runtime import eligible_runner
        from lighthead.integration.tensor_parallel.contract import geometry
        from lighthead.integration.vllm.contract import validate_config
        # HF snapshot uses the released name; the loaded vLLM HF config
        # may instead use the registry implementation name.
        c=dict(model_type='qwen4_moe',architectures=['Qwen4ExpForConditionalGeneration'],
               text_config=dict(model_type='qwen4_moe_text',vocab_size=248320,hidden_size=2048))
        hf=SimpleNamespace(model_type=c['model_type'],to_dict=lambda:c)
        head=SimpleNamespace(lm_head=object(),logits_processor=object())
        model=SimpleNamespace(language_model=head)
        torch=SimpleNamespace(float16='fp16',bfloat16='bf16')
        runner=SimpleNamespace(
            model_config=SimpleNamespace(dtype=torch.float16,hf_config=hf),
            scheduler_config=SimpleNamespace(async_scheduling=False,max_num_seqs=16),
            cache_config=SimpleNamespace(enable_prefix_caching=False))
        with patch.dict(sys.modules,{'torch':torch}):
            self.assertEqual(eligible_runner(runner,performance=True),(None,16))
            reason,_=eligible_runner(runner)
            self.assertIn('Qwen4ExpForConditionalGeneration',reason)
        self.assertIsNone(model_class_issue(model,hf,performance=True))
        self.assertIn('unexpected architecture',model_class_issue(model,hf))
        self.assertEqual(validate_config(c,performance=True),(248320,2048))
        self.assertEqual(geometry(c,performance=True),(248320,2048,124160))
        with self.assertRaisesRegex(ValueError,'unexpected architecture'):
            geometry(c)
        for field,bad in [('vocab_size',248321),('hidden_size',2049)]:
            invalid=dict(c,text_config=dict(c['text_config'],**{field:bad}))
            with self.assertRaisesRegex(ValueError,'unsupported aligned head geometry'):
                geometry(invalid,performance=True)
        self.assertEqual(validate_config(dict(c,model_type='unknown'),performance=True),(248320,2048))
        with self.assertRaisesRegex(ValueError,'unsupported model type'):
            validate_config(dict(c,model_type='unknown'))

    def test_model_state_uses_actual_projection(self):
        class Default:
            def compute_sample_logits(self,h):return h
        class Compatible(Default):
            num_new_sampled_tokens_per_step=1
        class Override(Compatible):
            def compute_sample_logits(self,h):return h+1
        class Speculative(Compatible):
            num_new_sampled_tokens_per_step=2
        module='vllm.v1.worker.gpu.model_states.default'
        with patch.dict(sys.modules,{module:SimpleNamespace(DefaultModelState=Default)}):
            hf=SimpleNamespace(model_type='qwen4_moe')
            self.assertTrue(model_state_ok(Compatible(),hf,performance=True))
            self.assertTrue(model_state_ok(Override(),hf,performance=True)) # numeric projection probe is still required
            self.assertFalse(model_state_ok(Speculative(),hf,performance=True))

    def test_signatures(self):
        class Runner:
            def sample(self,hidden_states,input_batch,grammar_output):pass
            def execute_model(self,scheduler_output):pass
        class Sampler:
            def sample(self,logits,expanded_idx_mapping,idx_mapping,idx_mapping_np,pos,input_ids,expanded_local_pos,seq_lens_upper_bound_np,return_logprobs):pass
        self.assertIsNone(rc.runner_api_issue(Runner,Sampler))
        class Changed(Runner):
            def sample(self,hidden_states,input_batch,grammar_output,other):pass
        self.assertIn('other',rc.runner_api_issue(Changed,Sampler))


if __name__=='__main__':unittest.main()
