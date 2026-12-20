"""Exercise native Qwen4 prompt handling without executing checkpoint code."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from lighthead.integration.vllm.workload import bank_tokens, tokenize, load_tokenizer


class Qwen4TokenizerTests(unittest.TestCase):
    def test_native_chat_without_jinja(self):
        tok = Mock(chat_template=None)
        tok.apply_chat_template.return_value = {'input_ids': [1, 2, 3]}
        self.assertEqual(tokenize(tok, 'hello', native_chat=True), [1, 2, 3])
        tok.apply_chat_template.assert_called_once_with(
            [{'role': 'user', 'content': 'hello'}], tokenize=True,
            add_generation_prompt=True, return_dict=True)
        tok.encode.assert_not_called()
        tok.apply_chat_template.return_value = SimpleNamespace(input_ids=[[4, 5]])
        self.assertEqual(tokenize(tok, 'hello', native_chat=True), [4, 5])

    def test_ordinary_tokenizer(self):
        tok = Mock(chat_template=None)
        tok.encode.return_value = [1, 2]
        self.assertEqual(tokenize(tok, 'hello'), [1, 2])
        tok.encode.assert_called_once_with('hello', add_special_tokens=True)
        tok.apply_chat_template.assert_not_called()

    def test_loader_opt_in(self):
        tokenizer = Mock()
        fake = SimpleNamespace(AutoTokenizer=tokenizer)
        with patch.dict('sys.modules', transformers=fake):
            load_tokenizer('checkpoint')
            tokenizer.from_pretrained.assert_called_once_with('checkpoint',
                local_files_only=True, trust_remote_code=False)
            load_tokenizer('checkpoint', trust_remote_code=True)
            tokenizer.from_pretrained.assert_called_with('checkpoint',
                local_files_only=True, trust_remote_code=True)

    def test_native_bank(self):
        with tempfile.TemporaryDirectory() as root:
            (Path(root)/'tiktoken.model').touch()
            a = SimpleNamespace(model=root,random_input=False,seed=1,
                                input_len=128,prompts=None,trust_remote_code=False)
            cfg = {'model_type': 'qwen4_moe'}
            with patch('lighthead.integration.vllm.workload.load_tokenizer') as loader:
                with self.assertRaisesRegex(ValueError, '--trust-remote-code'):
                    bank_tokens(a,cfg,2)
                loader.assert_not_called()
                a.trust_remote_code=True
                loader.return_value.chat_template=None
                loader.return_value.apply_chat_template.return_value={'input_ids':[1,2,3]}
                self.assertEqual(bank_tokens(a,cfg,2),[[1,2,3],[1,2,3]])
                loader.assert_called_once_with(root,trust_remote_code=True)
                loader.return_value.encode.assert_not_called()


if __name__ == '__main__':
    unittest.main()
