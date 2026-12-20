"""No GPU required for model contracts and row accounting."""
import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from lighthead.integration.vllm.contract import validate_config,model_class_ok,head_model,projection_issues
from lighthead.research.fallback_report import fallback_report


class MoEContract(unittest.TestCase):
    def test_moe_nvidia_and_canonical(self):
        for module in ('vllm.model_executor.models.qwen3_5','vllm.models.qwen3_5.nvidia.model'):
            wrapper=type('Qwen3_5MoeForConditionalGeneration',(),{'__module__':module})
            inner=type('Qwen3_5MoeForCausalLM',(),{'__module__':module})
            mod=SimpleNamespace(__name__=module,Qwen3_5MoeForCausalLM=inner,Qwen3_5MoeForConditionalGeneration=wrapper)
            c=dict(model_type='qwen3_5_moe',architectures=[wrapper.__name__],text_config=dict(model_type='qwen3_5_moe_text',vocab_size=248320,hidden_size=2048))
            hf=SimpleNamespace(model_type=c['model_type'],to_dict=lambda:c)
            model=wrapper();model.language_model=inner()
            with patch('importlib.import_module',return_value=mod):
                self.assertEqual(validate_config(c),(248320,2048))
                self.assertTrue(model_class_ok(model,hf))
                self.assertIs(head_model(model,hf),model.language_model)
                model.language_model=object()
                self.assertFalse(model_class_ok(model,hf))

    def test_qwen4_released_and_experimental_architectures(self):
        from lighthead.integration.vllm.contract import QWEN4_NVIDIA_MODULE
        from lighthead.integration.public_runtime import final_norm
        from lighthead.integration.tensor_parallel.contract import geometry
        module=QWEN4_NVIDIA_MODULE
        wrapper=type('Qwen4ExpForConditionalGeneration',(),{'__module__':module})
        inner=type('Qwen4ExpForCausalLM',(),{'__module__':module})
        mod=SimpleNamespace(__name__=module,Qwen4ExpForCausalLM=inner,Qwen4ExpForConditionalGeneration=wrapper)
        for family,arch,d in [('qwen4_exp','Qwen4ExpForConditionalGeneration',2560),
                              ('qwen4_moe','Qwen4MoeForConditionalGeneration',2048)]:
            c=dict(model_type=family,architectures=[arch],
                   text_config=dict(model_type=family+'_text',vocab_size=248320,hidden_size=d,tie_word_embeddings=False))
            hf=SimpleNamespace(model_type=family,to_dict=lambda:c)
            model=wrapper();model.language_model=inner()
            w=SimpleNamespace(shape=(248320,d),new_ones=lambda n:[1]*n)
            model.language_model.lm_head=SimpleNamespace(weight=w)
            with patch('importlib.import_module',return_value=mod) as imp:
                self.assertEqual(validate_config(c),(248320,d))
                self.assertTrue(model_class_ok(model,hf))
                imp.assert_called_with(module)
                self.assertEqual(final_norm(head_model(model,hf),hf),[1]*d)
                model.language_model=object()
                self.assertFalse(model_class_ok(model,hf))
            self.assertEqual(geometry(c),(248320,d,124160))
            c['architectures']=['Qwen3ForCausalLM']
            with self.assertRaisesRegex(ValueError,'unexpected architecture'):
                validate_config(c)

    def test_qwen4_checkpoint_preflight_without_single_norm(self):
        import json
        import sys
        import tempfile
        from pathlib import Path
        from lighthead.integration.vllm.contract import preflight
        class FakeOpen:
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def get_slice(self,key):
                self.assert_key=key
                if key!='language_model.lm_head.weight':raise AssertionError(key)
                return SimpleNamespace(get_shape=lambda:(248320,2048),get_dtype=lambda:'BF16')
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            c=dict(model_type='qwen4_moe',architectures=['Qwen4MoeForConditionalGeneration'],
                   text_config=dict(model_type='qwen4_moe_text',vocab_size=248320,hidden_size=2048,tie_word_embeddings=False))
            (p/'config.json').write_text(json.dumps(c))
            idx=p/'model.safetensors.index.json'
            idx.write_text(json.dumps({'weight_map':{'language_model.lm_head.weight':'head.safetensors'}}))
            with patch.dict(sys.modules,{'safetensors':SimpleNamespace(safe_open=lambda *a,**kw:FakeOpen())}):
                self.assertEqual(preflight(p),c)
                c['architectures']=['Qwen4ExpForConditionalGeneration']
                (p/'config.json').write_text(json.dumps(c))
                self.assertEqual(preflight(p,performance=True),c)
                with self.assertRaisesRegex(ValueError,'unexpected architecture'):
                    preflight(p)
                idx.write_text(json.dumps({'weight_map':{'language_model.lm_head.qweight':'head.safetensors'}}))
                # Performance delegates tensor name/layout checks to actual loaded head.
                self.assertEqual(preflight(p,performance=True),c)
                c['architectures']=['Qwen4MoeForConditionalGeneration']
                (p/'config.json').write_text(json.dumps(c))
                with self.assertRaisesRegex(ValueError,'quantized checkpoint tensor'):
                    preflight(p)

    def test_gemma_softcap_opt_in(self):
        c=dict(model_type='gemma4',architectures=['Gemma4ForConditionalGeneration'],text_config=dict(model_type='gemma4_text',vocab_size=262144,hidden_size=2816,tie_word_embeddings=False,final_logit_softcapping=30.))
        self.assertEqual(validate_config(c),(262144,2816))
        hf=SimpleNamespace(model_type='gemma4',to_dict=lambda:c)
        class Unquantized:pass
        w=SimpleNamespace(dtype='half',shape=(262144,2816),is_contiguous=lambda:True)
        lm=SimpleNamespace(weight=w,tp_size=1,quant_method=Unquantized(),bias=None)
        lp=SimpleNamespace(head_dtype='half',org_vocab_size=262144,scale=1.,soft_cap=30.,logits_as_input=False)
        kw=dict(shape=w.shape,vocab=262144,tp=1,model_dtype='half',allowed_dtypes=('half',),quant_methods=(Unquantized,))
        self.assertTrue(projection_issues(None,hf,lm,lp,**kw))
        self.assertEqual(projection_issues(None,hf,lm,lp,allow_softcap=True,**kw),[])
        w.shape=(131072,2816);lm.tp_size=2
        kw.update(shape=w.shape,tp=2)
        self.assertTrue(projection_issues(None,hf,lm,lp,**kw))
        self.assertEqual(projection_issues(None,hf,lm,lp,allow_softcap=True,**kw),[])
        lp.soft_cap=15.
        self.assertTrue(projection_issues(None,hf,lm,lp,allow_softcap=True,**kw))


class FallbackReport(unittest.TestCase):
    def test_tp1(self):
        counts={'lighthead_runtime_m4_attempted':10,'lighthead_runtime_m4_route0':6,
                'lighthead_runtime_m4_route1':1,'lighthead_runtime_m4_route2':1,
                'lighthead_runtime_m4_route3':1,'lighthead_runtime_m4_route4':1,
                'lighthead_runtime_bypass_m0':2}
        z,rows=fallback_report(dict(counts=counts),1,[4],42,40,24)
        self.assertTrue(z['fallback_accounting_complete'])
        self.assertEqual(z['unattempted_tokens'],2)
        self.assertEqual(z['fallback_pct_of_attempted'],40)
        self.assertEqual(z['dense_head_pct_of_attempted'],30)
        self.assertEqual(z['compact_sampler_rescue_rows'],4)
        self.assertEqual(len(rows),2)
        self.assertEqual(rows[0]['bypass_steps'],2)

    def test_tp2_query(self):
        a=dict(shapes={'4':dict(attempted_rows=40,fast_rows=20,primary_rows=15,sparse_rescue_rows=5,dense_fallback_rows=12,full_stock_rows=8,compact_sampler_rescue_rows=3)})
        z,rows=fallback_report([a,a],2,[4],44,40,20,True)
        self.assertTrue(z['fallback_accounting_complete'])
        self.assertEqual(z['full_stock_rows'],8)
        self.assertEqual(z['dense_head_pct_of_attempted'],50)
        self.assertEqual(rows[0]['sparse_rescue_rows'],5)

    def test_tp2_legacy(self):
        a=dict(shapes={'4':dict(global_fast=7,global_fallback=3,candidate_native=2)})
        z,_=fallback_report([a,a],2,[4],44,40,28)
        self.assertTrue(z['fallback_accounting_complete'])
        self.assertEqual(z['full_stock_rows'],12)
        self.assertEqual(z['compact_sampler_rescue_rows'],8)


@unittest.skipUnless(importlib.util.find_spec('torch'),'torch not installed')
class SoftcapTable(unittest.TestCase):
    def test_plateaus_and_sentinel(self):
        import torch
        from lighthead.integration.vllm.softcap import Softcap16,FP16Softcap
        for device in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
            for dtype in (torch.float16,torch.bfloat16):
                adapter=Softcap16(30.,device,dtype)
                raw=adapter.raw
                lower=adapter.widen(raw)
                self.assertTrue(bool((lower<=raw).all()))
                self.assertTrue(torch.equal(adapter.transform(lower.to(dtype)),adapter.transform(raw.to(dtype))))
                capped=adapter.transform(raw.to(dtype))
                first=torch.searchsorted(capped.float().contiguous(),capped.float().contiguous())
                self.assertTrue(torch.equal(lower,raw[first]))
                self.assertTrue(bool((lower<raw).any()))
                # Off-grid thresholds may only move downward. The dynamic
                # large-K sentinel must remain infinity until re-emission.
                q=torch.tensor([1.0001,30.001,-30.001,float('inf'),-float('inf')],device=device)
                widened=adapter.widen(q)
                self.assertTrue(bool((widened<=q).all()))
                self.assertTrue(torch.equal(widened[-2:],q[-2:]))
                x=torch.tensor([[1.,-float('inf')]],dtype=dtype,device=device)
                keys=torch.tensor([[1,2]],device=device)
                self.assertTrue(bool(torch.isneginf(adapter.compact(x,keys,2)[0,1])))
                self.assertEqual(adapter.compact(x,keys,2).dtype,dtype)
            self.assertEqual(FP16Softcap(30.,device).dtype,torch.float16)


if __name__=='__main__':unittest.main()

