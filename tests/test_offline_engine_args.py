"""Text-only offline benchmarks must not allocate Gemma4 media budgets."""
import json
import tempfile
import unittest
from pathlib import Path

from lighthead.integration.vllm.offline import engine_args


class OfflineEngineArgs(unittest.TestCase):
    def test_gemma4_text_only_without_increasing_scheduled_tokens(self):
        with tempfile.TemporaryDirectory() as root:
            config=Path(root)/'config.json'
            for c in (1,16,32):
                settings=dict(model=root,concurrency=c,input_len=128,output_len=128,
                    max_model_len=1024,dtype='bfloat16',linear_backend='marlin',
                    gpu_memory_utilization=.6,kv_cache_memory_bytes=4294967296)
                for family in ('gemma4','qwen3_5','qwen3_5_moe','gemma4_text'):
                    config.write_text(json.dumps(dict(model_type=family)),encoding='utf-8')
                    args=engine_args(settings)
                    self.assertEqual(args.get('language_model_only',False),family=='gemma4')
                    self.assertEqual(args['max_num_batched_tokens'],max(1024,c*128))
                    self.assertEqual(args['max_model_len'],1024)
                    self.assertEqual(args['max_num_seqs'],c)

    def test_auto_backend_for_fp8(self):
        from lighthead.research.serving_eval import parser
        self.assertEqual(parser(False).parse_args(['--linear-backend','auto']).linear_backend,'auto')
        self.assertEqual(parser(False).parse_args([]).linear_backend,'marlin')
        args=engine_args(dict(model='org/model',concurrency=1,input_len=128,
            output_len=128,linear_backend='auto',gpu_memory_utilization=.6,
            kv_cache_memory_bytes=4294967296))
        self.assertEqual(args['linear_backend'],'auto')

    def test_trust_remote_code_opt_in(self):
        from lighthead.research.serving_eval import parser
        self.assertFalse(parser(False).parse_args([]).trust_remote_code)
        self.assertTrue(parser(False).parse_args(['--trust-remote-code']).trust_remote_code)
        settings=dict(model='org/model',concurrency=1,input_len=128,
            output_len=128,linear_backend='auto',gpu_memory_utilization=.6,
            kv_cache_memory_bytes=4294967296)
        self.assertNotIn('trust_remote_code',engine_args(settings,tp=2))
        self.assertTrue(engine_args(dict(settings,trust_remote_code=True),tp=2)['trust_remote_code'])

    def test_unresolved_model_id_keeps_existing_defaults(self):
        args=engine_args(dict(model='org/model',concurrency=1,input_len=128,
            output_len=128,linear_backend='marlin',gpu_memory_utilization=.6,
            kv_cache_memory_bytes=4294967296))
        self.assertNotIn('language_model_only',args)


if __name__=='__main__':
    unittest.main()
