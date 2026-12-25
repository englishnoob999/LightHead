"""Periodic snapshots require an explicit output sink; no torch/CUDA required."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock,patch

from . import periodic_diagnostics_enabled


def identity_decorator():
    return lambda fn:fn


class TestPeriodicDiagnostics(unittest.TestCase):
    def test_positive_gate(self):
        for env,expected in (
            ({},False),
            ({'LIGHTHEAD_EXPLICIT_DIAGNOSTICS':'0'},False),
            ({'LIGHTHEAD_DIAGNOSTICS_FILE':''},False),
            ({'LIGHTHEAD_DIAGNOSTICS_FILE':'stats.json'},True),
            ({'LIGHTHEAD_DIAGNOSTICS_FILE':'stats.json','LIGHTHEAD_EXPLICIT_DIAGNOSTICS':'0'},True),
            ({'LIGHTHEAD_DIAGNOSTICS_FILE':'stats.json','LIGHTHEAD_EXPLICIT_DIAGNOSTICS':'1'},False),
        ):
            with self.subTest(env=env),patch.dict(os.environ,env,clear=True):
                self.assertEqual(periodic_diagnostics_enabled(),expected)

    def test_bootstrap_periodic_flush(self):
        for path,explicit,periodic in ((None,None,False),(None,'0',False),
                ('stats.json',None,True),('stats.json','0',True),('stats.json','1',False)):
            class Runner:
                def execute_model(self,scheduler_output):return scheduler_output
                def sample(self):return 'sample'
                def load_model(self):return 'load'

            class Processor:
                def _apply_head(self,lm_head,hidden_states,embedding_bias=None):return hidden_states

            modules={
                'torch':NS(inference_mode=identity_decorator),
                'vllm.v1.worker.gpu.model_runner':NS(GPUModelRunner=Runner),
                'vllm.model_executor.layers.logits_processor':NS(LogitsProcessor=Processor),
            }
            env={}
            if path is not None:env['LIGHTHEAD_DIAGNOSTICS_FILE']=path
            if explicit is not None:env['LIGHTHEAD_EXPLICIT_DIAGNOSTICS']=explicit
            with self.subTest(env=env),patch.dict(os.environ,env,clear=True),patch.dict(sys.modules,modules):
                spec=importlib.util.spec_from_file_location(__package__+'._test_plugin',
                    Path(__file__).with_name('plugin.py'))
                plugin=importlib.util.module_from_spec(spec);spec.loader.exec_module(plugin)
                plugin.flush=Mock()
                original_sample=Runner.sample
                plugin.install()
                self.assertEqual(Runner.sample is not original_sample,periodic)
                r=Runner()
                for i in range(32):
                    self.assertEqual(r.execute_model(i),i)
                    self.assertEqual(r.sample(),'sample')
                self.assertEqual(plugin.STEPS,32)
                self.assertEqual(plugin.flush.call_count,4 if periodic else 0)

    def test_explicit_file_flush_not_gated(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(sys.modules,{'torch':NS()}):
            spec=importlib.util.spec_from_file_location(__package__+'._test_plugin',
                Path(__file__).with_name('plugin.py'))
            plugin=importlib.util.module_from_spec(spec);spec.loader.exec_module(plugin)
            path=Path(d)/'stats.json'
            with patch.dict(os.environ,{'LIGHTHEAD_DIAGNOSTICS_FILE':str(path),
                                      'LIGHTHEAD_EXPLICIT_DIAGNOSTICS':'1'},clear=True):
                self.assertFalse(periodic_diagnostics_enabled())
                plugin.COUNTS['attempts']=17
                plugin.flush()
                self.assertEqual(json.loads(path.read_text())['counts'],{'attempts':17})


if __name__=='__main__':unittest.main(verbosity=2)
