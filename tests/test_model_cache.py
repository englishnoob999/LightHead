import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from lighthead.data.model_cache import resolve_model, validate_snapshot, cached_revision
from lighthead.integration.vllm.contract import checkpoint_tensor, checkpoint_head_name


def fixture(root):
    path = Path(root) / 'snapshot'
    path.mkdir()
    (path / 'config.json').write_text('{}')
    (path / 'tokenizer.json').write_text('{}')
    (path / 'model.safetensors').touch()
    return path


class ModelCacheTests(unittest.TestCase):
    def test_exact_cached_revision_without_repo_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / 'models--org--model'
            commit = 'a' * 40
            (repo / 'refs').mkdir(parents=True)
            (repo / 'refs' / 'main').write_text(commit)
            (repo / 'snapshots').mkdir()
            path = fixture(repo / 'snapshots')
            target = path.rename(repo / 'snapshots' / commit)
            self.assertEqual(cached_revision('org/model', 'main', tmp), target)
            self.assertEqual(cached_revision('org/model', commit, tmp), target)
            with self.assertRaises(OSError):
                cached_revision('org/model', 'other', tmp)
            with self.assertRaises(ValueError):
                cached_revision('org/model', '../other', tmp)
            (target / 'model.safetensors').unlink()
            with self.assertRaisesRegex(ValueError, 'Missing model.safetensors'):
                cached_revision('org/model', 'main', tmp)

    def test_local_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = fixture(tmp)
            download = Mock()
            self.assertEqual(resolve_model(str(path), download=download), path)
            download.assert_not_called()

    def test_cache_hit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = fixture(tmp)
            download = Mock(return_value=str(path))
            self.assertEqual(resolve_model('org/model', 'abc', download=download), path)
            download.assert_called_once_with(repo_id='org/model', revision='abc', local_files_only=True)

    def test_native_qwen4_cached_tokenizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = fixture(tmp)
            (path / 'tokenizer.json').unlink()
            (path / 'config.json').write_text(json.dumps({'model_type': 'qwen4_moe'}))
            for name in ('tiktoken.model', 'tokenizer_config.json',
                         'tokenization_qwen4.py', 'encoding_qwen4.py'):
                (path / name).touch()
            download = Mock(return_value=str(path))
            self.assertEqual(resolve_model('org/model', download=download), path)
            download.assert_called_once_with(repo_id='org/model', revision='main', local_files_only=True)
            for name in ('tokenization_qwen4.py', 'encoding_qwen4.py'):
                (path / name).unlink()
                self.assertEqual(validate_snapshot(path),path)
            (path / 'tokenizer_config.json').unlink()
            with self.assertRaisesRegex(ValueError,'tokenizer_config.json'):
                validate_snapshot(path)

    def test_cache_miss(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = fixture(tmp)
            download = Mock(side_effect=[FileNotFoundError('missing'), str(path)])
            self.assertEqual(resolve_model('org/model', download=download), path)
            self.assertFalse(download.call_args.kwargs['local_files_only'])
            self.assertNotIn('local_dir', download.call_args.kwargs)

    def test_offline_miss(self):
        download = Mock(side_effect=FileNotFoundError('missing'))
        with self.assertRaisesRegex(RuntimeError, 'No complete cached model'):
            resolve_model('org/model', local_only=True, download=download)
        self.assertEqual(download.call_count, 1)

    def test_refresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = fixture(tmp)
            download = Mock(return_value=str(path))
            resolve_model('org/model', refresh=True, download=download)
            self.assertEqual(download.call_count, 1)
            self.assertFalse(download.call_args.kwargs['local_files_only'])

    def test_incomplete_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = fixture(tmp)
            (path / 'model.safetensors').unlink()
            (path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'lm_head.weight': 'head.safetensors', 'model.norm.weight': 'norm.safetensors'}}))
            (path / 'head.safetensors').touch()
            with self.assertRaisesRegex(ValueError, 'Missing checkpoint shard'):
                validate_snapshot(path)
            (path / 'norm.safetensors').touch()
            self.assertEqual(validate_snapshot(path), path)

    def test_wrapped_moe_sharded_cache_hit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = fixture(tmp)
            (path / 'model.safetensors').unlink()
            cfg = {'model_type': 'qwen3_5_moe', 'tie_word_embeddings': False,
                   'text_config': {'model_type': 'qwen3_5_moe_text'}}
            weights = {'lm_head.weight': 'head.safetensors',
                       'model.language_model.norm.weight': 'norm.safetensors'}
            (path / 'config.json').write_text(json.dumps(cfg))
            (path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': weights}))
            for shard in weights.values():
                (path / shard).touch()
            download = Mock(return_value=str(path))
            self.assertEqual(resolve_model('org/model', download=download), path)
            download.assert_called_once_with(repo_id='org/model', revision='main', local_files_only=True)
            self.assertEqual(checkpoint_tensor(path, cfg, 'model.norm.weight'),
                             (path / 'norm.safetensors', 'model.language_model.norm.weight'))
            self.assertEqual(checkpoint_head_name(cfg), 'lm_head.weight')

    def test_tied_gemma_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = fixture(tmp)
            (path / 'model.safetensors').unlink()
            cfg = {'model_type': 'gemma4',
                   'text_config': {'model_type': 'gemma4_text', 'tie_word_embeddings': True}}
            weights = {'model.language_model.embed_tokens.weight': 'emb.safetensors',
                       'model.language_model.norm.weight': 'norm.safetensors'}
            (path / 'config.json').write_text(json.dumps(cfg))
            (path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': weights}))
            for shard in weights.values():
                (path / shard).touch()
            self.assertEqual(validate_snapshot(path), path)
            self.assertEqual(checkpoint_tensor(path, cfg, checkpoint_head_name(cfg)),
                             (path / 'emb.safetensors', 'model.language_model.embed_tokens.weight'))

    def test_quantized_head_is_complete_but_preflight_rejects(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = fixture(tmp)
            (path / 'model.safetensors').unlink()
            cfg = {'model_type': 'qwen3_5_moe', 'tie_word_embeddings': False,
                   'text_config': {'model_type': 'qwen3_5_moe_text'}}
            weights = {'lm_head.qweight': 'head.safetensors',
                       'lm_head.scales': 'head.safetensors',
                       'model.language_model.norm.weight': 'norm.safetensors'}
            (path / 'config.json').write_text(json.dumps(cfg))
            (path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': weights}))
            for shard in weights.values():
                (path / shard).touch()
            self.assertEqual(validate_snapshot(path), path)
            with self.assertRaisesRegex(ValueError, 'quantized checkpoint tensor lm_head.weight.*lm_head.qweight'):
                checkpoint_tensor(path, cfg, checkpoint_head_name(cfg))

    def test_empty_weight_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = fixture(tmp)
            (path / 'model.safetensors').unlink()
            (path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {}}))
            with self.assertRaisesRegex(ValueError, 'invalid checkpoint weight_map'):
                validate_snapshot(path)

    def test_missing_local_path(self):
        download = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'Checkpoint directory not found'):
                resolve_model(str(Path(tmp) / 'nonexistent' / 'model'), download=download)
        download.assert_not_called()

    def test_conflicting_modes(self):
        with self.assertRaisesRegex(ValueError, 'both cache-only and refresh'):
            resolve_model('org/model', local_only=True, refresh=True, download=Mock())


if __name__ == '__main__':
    unittest.main()
