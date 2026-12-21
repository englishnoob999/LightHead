"""Repo IDs are resolved before offline workers; local paths remain supported."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from . import serving_eval as speed, same_state, e2e_accuracy
from lighthead.integration.vllm.contract import resolve_evaluation_model


class ResolutionTests(unittest.TestCase):
    def test_environment_and_preflight(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {
            'MODEL_REVISION':'test-commit', 'HF_HUB_OFFLINE':'1',
            'LIGHTHEAD_HF_LOCAL_ONLY':'0', 'LIGHTHEAD_HF_REFRESH':'0'}, clear=True):
            path=Path(d)
            with patch('lighthead.data.model_cache.resolve_model',return_value=path) as resolve, patch('lighthead.integration.vllm.contract.preflight',return_value={'vocab_size':4096}) as preflight:
                self.assertEqual(resolve_evaluation_model('org/model'),(path,{'vocab_size':4096}))
                resolve.assert_called_once_with('org/model','test-commit',local_only=True,refresh=False)
                preflight.assert_called_once_with(path,performance=False)

    def test_direct_workloads_for_verification_and_demo(self):
        self.assertIs(e2e_accuracy.direct_workloads,same_state.direct_workloads)
        for verifier in (True,False):
            with self.subTest(verifier=verifier), tempfile.TemporaryDirectory() as d:
                a=speed.parser(not verifier,same_state=verifier).parse_args(['--model','org/model','--batch-sizes','1','4','--waves','1'])
                self.assertEqual(a.model,'org/model')
                with patch('lighthead.integration.vllm.contract.resolve_evaluation_model',return_value=(Path(d),{})) as resolve, patch('lighthead.integration.vllm.workload.bank_tokens',side_effect=lambda a,c,n:[[1]]*n):
                    cases=list(same_state.direct_workloads(a))
                    resolve.assert_called_once_with('org/model',performance=True)
                    self.assertEqual(len(cases),2)
                    self.assertTrue(all(s['model']==d for s,_ in cases))

    def test_failed_model_resolution_does_not_create_benchmark_output(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'out'
            a=speed.parser(False).parse_args(['--model','org/model','--out',str(out)])
            with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'0','VLLM_ENABLE_V1_MULTIPROCESSING':'0'}), patch('lighthead.research.serving_eval.subprocess.run',return_value=NS(returncode=0,stdout='1\n',stderr='')), patch('lighthead.integration.vllm.contract.resolve_evaluation_model',side_effect=ValueError('missing model')):
                with self.assertRaisesRegex(ValueError,'missing model'):speed.run(a)
            self.assertFalse(out.exists())

    def test_explicit_relative_path_is_not_normalized_as_repo_id(self):
        self.assertEqual(speed.parser(False).parse_args(['--model','./org/model']).model,'./org/model')

if __name__=='__main__':unittest.main(verbosity=2)
