#!/usr/bin/env python3
"""Prepare the installed vLLM bench extra and a pinned Spec-Bench dataset.

Do not install a new vLLM wheel or replace the image's GPU/model stack.
The workspace bind mount and pip cache keep the downloaded dataset and
package files across container recreations.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path
from urllib.request import urlopen

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

SPEC_URL = ("https://raw.githubusercontent.com/hemingkx/Spec-Bench/"
            "66230f10cb0a02aced5ef3ce1e85163c16160454/data/spec_bench/question.jsonl")
CORE = {"vllm", "torch", "torchvision", "torchaudio", "triton", "humming",
        "humming-kernels", "transformers", "tokenizers", "safetensors", "numpy",
        "huggingface-hub", "xformers"}


def bench_requirements(requires):
    result = []
    for line in requires or ():
        r = Requirement(line)
        if r.marker and r.marker.evaluate({"extra": "bench"}) and not r.marker.evaluate({"extra": ""}):
            r.marker = None
            result.append(r)
    return result


def needs_install(req):
    try:
        version = metadata.version(req.name)
    except metadata.PackageNotFoundError:
        return True
    return bool(req.specifier and not req.specifier.contains(version, prereleases=True))


def protected_constraints(distributions):
    pins = {}
    for dist in distributions:
        name = dist.metadata.get("Name")
        if not name:
            continue
        key = canonicalize_name(name)
        if key in CORE or key.startswith(("nvidia-", "cuda-", "pytorch-triton", "flashinfer", "flash-attn", "humming")):
            pins[key] = dist.version
    return "".join(f"{name}=={version}\n" for name, version in sorted(pins.items()))


def bench_available():
    executable = shutil.which("vllm")
    if not executable:
        raise RuntimeError("vllm CLI not present in the base image")
    env = dict(os.environ, USE_LIGHTHEAD="0")
    result = subprocess.run([executable, "bench", "serve", "--help"],
                            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    return result.returncode == 0, result.stderr


def install_bench():
    reqs = bench_requirements(metadata.requires("vllm"))
    missing = [r for r in reqs if needs_install(r)]
    if not missing:
        ok, why = bench_available()
        if ok:
            print("vLLM bench already available.", flush=True)
            return
        if not reqs:
            raise RuntimeError("Installed vLLM has no bench extra: " + why)
    # Resolve only the installed release's extra requirements, never
    # 'vllm[bench]' from PyPI. Prevent indirect replacement of CUDA/Torch.
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt") as constraints:
        constraints.write(protected_constraints(metadata.distributions()))
        constraints.flush()
        cmd = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
               "--upgrade-strategy", "only-if-needed", "-c", constraints.name]
        if os.getenv("LIGHTHEAD_BENCH_OFFLINE", "0") == "1":
            cmd.append("--no-index")
        cmd += [str(r) for r in reqs]
        print("Preparing installed vLLM's bench dependencies:", ", ".join(map(str, reqs)), flush=True)
        subprocess.check_call(cmd)
    ok, why = bench_available()
    if not ok:
        raise RuntimeError("vllm bench serve is unavailable after dependency installation: " + why)


def validate_dataset(path):
    count = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            if not (isinstance(item, dict) and isinstance(item.get("turns"), list)
                    and item["turns"] and all(isinstance(t, str) for t in item["turns"])):
                raise ValueError(f"Invalid Spec-Bench record at line {count + 1}")
            count += 1
    if not count:
        raise ValueError("Empty Spec-Bench dataset")
    return count


def prepare_dataset(target):
    target = Path(target)
    if target.exists():
        count = validate_dataset(target)
        print(f"Spec-Bench: using existing {target} ({count} prompts).", flush=True)
        return
    if os.getenv("LIGHTHEAD_BENCH_OFFLINE", "0") == "1":
        raise RuntimeError(f"Offline benchmark setup: missing {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=target.name+".", suffix=".tmp", dir=target.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as out, urlopen(SPEC_URL, timeout=60) as src:
            shutil.copyfileobj(src, out)
        count = validate_dataset(tmp)
        os.replace(tmp, target)
        print(f"Spec-Bench: downloaded {target} ({count} prompts).", flush=True)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    install_bench()
    prepare_dataset(os.getenv("LIGHTHEAD_SPEC_BENCH_PATH", "/workspace/spec_bench.jsonl"))


if __name__ == "__main__":
    main()
