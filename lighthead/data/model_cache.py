"""Resolve a local checkpoint or Hugging Face model ID to a cache snapshot.

No model copy or symlink into /models is created. An existing complete snapshot
is preferred, including when the machine has no network connection.
"""
import argparse
import json
import os
import re
from pathlib import Path
import sys


def enabled(name):
    return os.environ.get(name, '0').strip().lower() in ('1', 'true', 'yes', 'on')


def snapshot_identity(path):
    """Decode a standard HF cache path without touching the cache filesystem."""
    parts = str(path).replace('\\', '/').rstrip('/').split('/')
    for i in range(len(parts) - 2):
        repo, snapshots, revision = parts[i:i + 3]
        if (repo.startswith('models--') and snapshots == 'snapshots'
                and re.fullmatch(r'[0-9a-f]{40}', revision)):
            model_id = repo[len('models--'):].replace('--', '/', 1)
            if model_id:
                return model_id, revision
    return None, None


def model_metadata(requested, resolved, requested_revision=None):
    """Preserve the CLI model and pinned snapshot separately from the load path."""
    repo, revision = snapshot_identity(resolved)
    if repo is None:
        repo, revision = snapshot_identity(requested)
    return dict(model_requested=str(requested), model_id=repo or str(requested),
                model_revision=revision, model_requested_revision=requested_revision)


def validate_snapshot(path):
    """Validate snapshot file completeness, independent of LM Head architecture.

    Model-specific tensor/layout validation belongs in the consumer preflight.
    A complete but unsupported checkpoint must not cause another download.
    """
    path = Path(path).expanduser().resolve()
    if not path.is_dir():
        raise ValueError(f'Checkpoint directory not found: {path}')
    if not (path / 'config.json').is_file():
        raise ValueError(f'Missing config.json in {path}')
    index = path / 'model.safetensors.index.json'
    if index.is_file():
        weight_map = json.loads(index.read_text())['weight_map']
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError('Empty or invalid checkpoint weight_map')
        for name in set(weight_map.values()):
            if not (path / name).is_file():
                raise ValueError(f'Missing checkpoint shard: {name}')
    elif not (path / 'model.safetensors').is_file():
        raise ValueError(f'Missing model.safetensors or shard index in {path}')
    # Native Qwen4 uses a tiktoken vocabulary and Python chat encoder.
    # Do not substitute the compatibility tokenizer (different control-token IDs).
    if (path / 'tiktoken.model').is_file():
        # AutoTokenizer resolves the actual Python module from tokenizer_config.
        # Do not assume custom tokenizer source filenames from model_type.
        if not (path / 'tokenizer_config.json').is_file():
            raise ValueError(f'Missing tokenizer file: tokenizer_config.json in {path}')
    elif not any((path / name).is_file() for name in
                 ('tokenizer.json', 'tokenizer.model', 'spiece.model', 'vocab.json', 'vocab.txt', 'tokenizer_config.json')):
        raise ValueError(f'Missing tokenizer files in {path} (expected tokenizer data or tokenizer_config.json)')
    return path


def cached_revision(ref, revision, cache_dir):
    """Resolve exactly the requested cached revision, ignoring repo-only metadata.

    Never choose a different snapshot just because it looks complete.
    The caller still validates all inference-required checkpoint files.
    """
    import re
    if not re.fullmatch(r'[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?', ref) or any(part in ('.', '..') for part in ref.split('/')):
        raise ValueError('invalid model ID')
    repo = Path(cache_dir) / ('models--' + ref.replace('/', '--'))
    if re.fullmatch(r'[0-9a-f]{40}', revision):
        commit = revision
    else:
        relative = Path(revision)
        if relative.is_absolute() or not relative.parts or '..' in relative.parts:
            raise ValueError('invalid revision')
        commit = (repo / 'refs' / relative).read_text().strip()
    if not re.fullmatch(r'[0-9a-f]{40}', commit):
        raise ValueError('invalid cached commit hash')
    return validate_snapshot(repo / 'snapshots' / commit)


def resolve_model(ref, revision='main', *, local_only=False, refresh=False, download=None):
    path = Path(ref).expanduser()
    if path.exists() or path.is_absolute() or ref.startswith(('./', '../', '~')):
        return validate_snapshot(path)
    if local_only and refresh:
        raise ValueError('Cannot request both cache-only and refresh')
    if download is None:
        from huggingface_hub import snapshot_download, constants
        download = snapshot_download
        if not refresh:
            try:
                return cached_revision(ref, revision, constants.HF_HUB_CACHE)
            except (OSError, ValueError) as exc:
                if local_only:
                    # Fall through to the Hub's cache resolver for additional diagnostics.
                    print(f'Direct cache resolution: {exc}', file=sys.stderr)
    # snapshot_download uses HF_HOME / HF_HUB_CACHE and HF_TOKEN automatically.
    # Do not supply local_dir: weights must remain in the standard cache layout.
    if not refresh:
        try:
            snapshot = download(repo_id=ref, revision=revision, local_files_only=True)
            return validate_snapshot(snapshot)
        except Exception as exc:
            if local_only:
                raise RuntimeError(f'No complete cached model {ref}@{revision}: {exc}') from exc
            print(f'Cache incomplete/unavailable for {ref}@{revision}; retrieving missing files.', file=sys.stderr)
    snapshot = download(repo_id=ref, revision=revision, local_files_only=False,
                        allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt',
                                        '*.tiktoken', '*.jinja', '*.py', '*.vocab', '*.merges'])
    return validate_snapshot(snapshot)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', nargs='?', default=os.environ.get('MODEL_ID', 'JunHowie/Qwen3-8B-GPTQ-Int4'))
    parser.add_argument('--revision', default=os.environ.get('MODEL_REVISION', 'main'))
    parser.add_argument('--local-only', action='store_true', default=enabled('LIGHTHEAD_HF_LOCAL_ONLY') or enabled('HF_HUB_OFFLINE'))
    parser.add_argument('--refresh', action='store_true', default=enabled('LIGHTHEAD_HF_REFRESH'))
    args = parser.parse_args()
    try:
        print(resolve_model(args.model, args.revision, local_only=args.local_only, refresh=args.refresh))
    except Exception as exc:
        parser.exit(1, f'Model resolution failed: {exc}\n')


if __name__ == '__main__':
    main()
