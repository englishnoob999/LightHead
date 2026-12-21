"""CPU integration tests for dynamic evaluation and plugin deployment (no CUDA)."""
import os,unittest
from unittest.mock import patch
from lighthead.integration.vllm.offline import engine_args,lengths,LightHeadTP1WorkerExtension
from lighthead.native.lt_backend.cache import identity_config

class TestPlugin(unittest.TestCase):
    def test_lengths(self):
        for c in range(1,17):
            ls=lengths(c,512,True);self.assertEqual(ls,[max(1,(i+1)*512//c) for i in range(c)])
            self.assertEqual(lengths(c,512,False),[512]*c)
            self.assertEqual(set(sum(n>i for n in ls) for i in range(512)),set(range(1,c+1)))
    def test_engine_args(self):
        a=dict(model='/models/qwen',concurrency=4,input_len=128,output_len=512,linear_backend='marlin',gpu_memory_utilization=.6,kv_cache_memory_bytes=2**32)
        kw=engine_args(a);self.assertEqual(kw['tensor_parallel_size'],1);self.assertEqual(kw['max_num_seqs'],4);self.assertEqual(kw['max_model_len'],1024)
        self.assertFalse(kw['enable_prefix_caching']);self.assertFalse(kw['async_scheduling'])
        self.assertEqual(kw['compilation_config']['cudagraph_mode'],'FULL_DECODE_ONLY')
    def test_named_rpc(self):
        with patch('lighthead.integration.vllm.live.flush_worker',return_value={'mode':'speed'}) as fn:
            self.assertEqual(LightHeadTP1WorkerExtension().lighthead_tp1_flush_diagnostics(True),{'mode':'speed'});fn.assert_called_once_with(True)
    def test_cache_excludes_workload(self):
        self.assertEqual(identity_config(dict(asset='a',offline_bench={'waves':3},root='b')),dict(asset='a'))
    def test_plugin_noop(self):
        from lighthead.integration.bootstrap import register
        with patch.dict(os.environ,{},clear=True):register()
    def test_legacy_profile_rejected(self):
        from lighthead.integration.bootstrap import register
        for key in ('LIGHTHEAD_PLUGIN_CONFIG','LIGHTHEAD_RUNTIME_CONFIG','LIGHTHEAD_TP_CONFIG','LIGHTHEAD_TRACE_FILE'):
            with self.subTest(key=key),patch.dict(os.environ,{key:'old.json'},clear=True),patch('lighthead.integration.public_runtime.register') as hook:
                with self.assertRaisesRegex(RuntimeError,'Legacy LightHead profiles were removed'):
                    register()
                hook.assert_not_called()

if __name__=='__main__':unittest.main(verbosity=2)
