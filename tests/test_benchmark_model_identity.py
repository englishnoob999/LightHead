"""CPU-only regression coverage for benchmark checkpoint provenance."""
import json
import os
from pathlib import Path
from subprocess import CompletedProcess
import tempfile
import unittest
from unittest.mock import patch

from lighthead.data.model_cache import model_metadata, snapshot_identity
from lighthead.research import serving_eval
from lighthead.research.same_state import source_workloads

REVISION = 'a' * 40
REPO = 'arbitrary-org/unseen-model'


class BenchmarkModelIdentityTests(unittest.TestCase):
    def test_identity_is_independent_of_cache_root_and_revision(self):
        for cache in ('/l40s/cache', '/spark/huggingface/hub', 'C:/cache'):
            for revision in (REVISION, 'b' * 40):
                resolved = f'{cache}/models--arbitrary-org--unseen-model/snapshots/{revision}'
                self.assertEqual(snapshot_identity(resolved), (REPO, revision))
                self.assertEqual(model_metadata(REPO, resolved, 'main'),
                                 dict(model_requested=REPO, model_id=REPO,
                                      model_revision=revision, model_requested_revision='main'))
                self.assertEqual(model_metadata(resolved, resolved)['model_id'], REPO)
        self.assertEqual(snapshot_identity('/cache/models--gpt2/snapshots/' + REVISION),
                         ('gpt2', REVISION))
        self.assertEqual(snapshot_identity('/other/' + REVISION), (None, None))
        self.assertEqual(model_metadata('./local-model', '/other/' + REVISION)['model_id'],
                         './local-model')

    def test_controller_persists_identity_for_benchmark_and_same_state(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Deliberately opaque resolved path: using basename or a fixed hash map
            # would fail; the original CLI --model must survive independently.
            resolved = root / 'opaque-cache' / REVISION
            out = root / 'rfc_unseen'
            args = serving_eval.parser(False).parse_args([
                '--model', REPO, '--out', str(out), '--batch-sizes', '1',
                '--stock-repeats', '2', '--speed-repeats', '2', '--assume-rn'])

            def fake_worker(config, log, **kwargs):
                session = json.loads(Path(config).read_text())
                for cfg_path in session['cases']:
                    cfg = json.loads(Path(cfg_path).read_text())
                    folder = Path(cfg['root'])
                    speed = cfg['mode'] == 'speed'
                    (folder / 'result.json').write_text(json.dumps(dict(
                        complete=True, tok_s=120 if speed else 100,
                        compact_fast_tokens=127 if speed else 0,
                        attempted_tokens=127 if speed else 0, tokens=128)))
                return 0

            with patch.dict(os.environ, {'VLLM_ENABLE_V1_MULTIPROCESSING': '0',
                                         'CUDA_VISIBLE_DEVICES': '0', 'MODEL_REVISION': 'test-tag'}), \
                 patch.object(serving_eval.subprocess, 'run', return_value=CompletedProcess([],0,stdout='1\n')), \
                 patch('lighthead.integration.vllm.contract.resolve_evaluation_model', return_value=(resolved, {})), \
                 patch('lighthead.integration.vllm.workload.bank_tokens', return_value=[[1]]), \
                 patch('lighthead.research.e2e_accuracy.run_worker', side_effect=fake_worker), \
                 patch.object(serving_eval, 'resolve_checkpoint_dtype'):
                self.assertEqual(serving_eval.run(args), out)
            man = json.loads((out / 'manifest.json').read_text())
            self.assertTrue(man['complete'])
            self.assertEqual(man['model_id'], REPO)
            self.assertEqual(man['model_requested'], REPO)
            self.assertEqual(man['model_requested_revision'], 'test-tag')
            self.assertIsNone(man['model_revision'])
            for job in man['jobs']:
                settings = json.loads((out / job['path'] / 'config.json').read_text())['settings']
                self.assertEqual(settings['model'], str(resolved))
                self.assertEqual(settings['model_id'], REPO)
                self.assertEqual(settings['model_requested'], REPO)
            settings, _ = next(source_workloads(out, None))
            self.assertEqual(settings['model_id'], REPO)
            self.assertEqual(settings['model'], str(resolved))


if __name__ == '__main__':
    unittest.main()
