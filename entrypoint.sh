#!/usr/bin/env bash
# Initialize the development container without replacing its GPU software stack.
set -euo pipefail
cd /workspace
# Some CUDA images provide python3 only; all first-party scripts use python3.
if ! command -v python >/dev/null 2>&1 && [[ $(id -u) == 0 ]]; then ln -s "$(command -v python3)" /usr/local/bin/python; fi
rm -f /tmp/lighthead-ready
export PYTHONPATH="/workspace${PYTHONPATH:+:$PYTHONPATH}"
export MAX_JOBS=${MAX_JOBS:-1}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-/cache/pip}
mkdir -p "$PIP_CACHE_DIR"

# The base image supplies the matching vLLM/PyTorch/CUDA/Humming versions.
python3 - <<'PY'
import torch, vllm, triton
from humming.layer import HummingLayer
from humming import ops
from humming.utils.weight import dequantize_weight
print('vLLM', vllm.__version__, 'Torch', torch.__version__, 'CUDA', torch.version.cuda, 'Triton', triton.__version__, flush=True)
if not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable: check GPU visibility and NVIDIA Container Toolkit')
print('GPU:', torch.cuda.get_device_name(0), flush=True)
PY

# Native extensions require compiler tools. Do not modify the GPU stack.
# Compose optionally prepares benchmark dependencies and data below.
missing=()
command -v ninja >/dev/null || missing+=(ninja-build)
command -v "${CXX:-g++}" >/dev/null || missing+=(g++)
if ((${#missing[@]})); then
    if [[ ${LIGHTHEAD_INSTALL_TOOLS:-0} != 1 || $(id -u) != 0 ]]; then
        echo "Missing build tools: ${missing[*]}; supply a development image or opt in with LIGHTHEAD_INSTALL_TOOLS=1" >&2
        exit 1
    fi
    apt-get update
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "${missing[@]}"
    rm -rf /var/lib/apt/lists/*
fi
python3 -m pip install --no-index --no-deps --no-build-isolation -e /workspace
python3 - <<'PY'
import huggingface_hub, safetensors, transformers
from importlib.metadata import entry_points
from importlib import metadata
p = next(e for e in entry_points(group='vllm.general_plugins') if e.name == 'lighthead')
print('LightHead', metadata.version('lighthead'), 'plugin:', p.load(), flush=True)
print('Hugging Face Hub', huggingface_hub.__version__, flush=True)
PY
# Compose enables benchmark setup by default; standalone/offline callers
# may leave it disabled. Existing datasets and dependencies are reused.
if [[ ${LIGHTHEAD_PREPARE_BENCH:-0} == 1 ]]; then
    python3 /workspace/scripts/prepare_bench.py
fi
# Readiness is set only after initialization succeeds; docker exec does not
# inherit runtime exports, so persistent environment belongs in compose.yaml.
touch /tmp/lighthead-ready
echo 'LightHead development environment ready.'
exec "$@"
