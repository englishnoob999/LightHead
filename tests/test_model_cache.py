import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from lighthead.data.model_cache import resolve_model, validate_snapshot, cached_revision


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

    def test_missing_local_path(self):
        download = Mock()
        with self.assertRaisesRegex(ValueError, 'Checkpoint directory not found'):
            resolve_model('/nonexistent/model', download=download)
        download.assert_not_called()

    def test_conflicting_modes(self):
        with self.assertRaisesRegex(ValueError, 'both cache-only and refresh'):
            resolve_model('org/model', local_only=True, refresh=True, download=Mock())


if __name__ == '__main__':
    unittest.main()
