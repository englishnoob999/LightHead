"""CPU checks for Qwen3.5 configuration and canonical floating tensor names."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from lighthead.integration.vllm.contract import (
    validate_config, checkpoint_head_name, checkpoint_tensor, model_class_ok, head_model, tied_storage_ok)


def config():
    return dict(model_type='qwen3_5',architectures=['Qwen3_5ForConditionalGeneration'],
                text_config=dict(model_type='qwen3_5_text',vocab_size=248320,hidden_size=4096,tie_word_embeddings=False))


class Qwen35Contract(unittest.TestCase):
    def test_nested_config(self):
        c=config()
        self.assertEqual(validate_config(c),(248320,4096))
        self.assertEqual(checkpoint_head_name(c),'lm_head.weight')
        c['text_config']['tie_word_embeddings']=True
        self.assertEqual(checkpoint_head_name(c),'model.embed_tokens.weight')
        for key,value in [('vocab_size',248321),('hidden_size',4097)]:
            c=config();c['text_config'][key]=value
            with self.assertRaises(ValueError):validate_config(c)
        c=config();c['architectures']=['unreviewed']
        with self.assertRaises(ValueError):validate_config(c)

    def test_checkpoint_names(self):
        # A fake index is sufficient for key resolution; the real preflight
        # separately checks shape and floating dtype through safetensors.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            keys={'model.language_model.norm.weight':'norm.safetensors',
                  'lm_head.weight':'head.safetensors',
                  'model.language_model.embed_tokens.weight':'emb.safetensors'}
            (root/'model.safetensors.index.json').write_text(json.dumps(dict(weight_map=keys)))
            for short,key in [('model.norm.weight','model.language_model.norm.weight'),
                              ('lm_head.weight','lm_head.weight'),
                              ('model.embed_tokens.weight','model.language_model.embed_tokens.weight')]:
                self.assertEqual(checkpoint_tensor(root,config(),short),(root/keys[key],key))
            with self.assertRaises(ValueError):checkpoint_tensor(root,config(),'lm_head.qweight')

    def test_exact_wrapper_identity(self):
        class Qwen3_5ForCausalLM:pass
        class Qwen3_5ForConditionalGeneration:pass
        mod=SimpleNamespace(Qwen3_5ForCausalLM=Qwen3_5ForCausalLM,
                            Qwen3_5ForConditionalGeneration=Qwen3_5ForConditionalGeneration)
        outer=Qwen3_5ForConditionalGeneration();outer.language_model=Qwen3_5ForCausalLM()
        hf=SimpleNamespace(model_type='qwen3_5',to_dict=config)
        with patch('importlib.import_module',return_value=mod):
            self.assertTrue(model_class_ok(outer,hf))
            self.assertIs(head_model(outer,hf),outer.language_model)
            self.assertTrue(tied_storage_ok(outer.language_model,hf,None))
            outer.language_model=object()
            self.assertFalse(model_class_ok(outer,hf))


if __name__=='__main__':unittest.main()
