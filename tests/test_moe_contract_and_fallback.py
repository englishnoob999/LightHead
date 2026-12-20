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
        from lighthead.integration.vllm.softcap import FP16Softcap
        for device in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
            adapter=FP16Softcap(30.,device)
            raw=adapter.raw
            lower=adapter.widen(raw)
            self.assertTrue(bool((lower<=raw).all()))
            self.assertTrue(torch.equal(adapter.transform(lower.half()),adapter.transform(raw.half())))
            capped=adapter.transform(raw.half())
            first=torch.searchsorted(capped.float().contiguous(),capped.float().contiguous())
            self.assertTrue(torch.equal(lower,raw[first]))
            x=torch.tensor([[1.,-float('inf')]],dtype=torch.float16,device=device)
            keys=torch.tensor([[1,2]],device=device)
            self.assertTrue(bool(torch.isneginf(adapter.compact(x,keys,2)[0,1])))


if __name__=='__main__':unittest.main()
