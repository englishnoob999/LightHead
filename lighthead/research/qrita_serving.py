"""Untimed stock-server dispatch witness; never installed in a measured arm."""
import functools
import hashlib
import inspect
import os
from pathlib import Path

from lighthead.utils.common import write

_installed = False


def binding(ops):
    """Resolve the actual flat or module-qualified vLLM Triton dispatch."""
    dispatch = getattr(ops, "apply_top_k_top_p", None)
    names = getattr(getattr(dispatch, "__code__", None), "co_names", ())
    nested = getattr(ops, "topk_topp_triton", None)
    owner = nested if nested is not None and (
        "topk_topp_triton" in names
        or not callable(getattr(ops, "apply_top_k_top_p_triton", None))
    ) else ops
    fn = getattr(owner, "apply_top_k_top_p_triton", None)
    if not getattr(ops, "HAS_TRITON", False) or not callable(fn):
        raise RuntimeError("vLLM native Triton top-k/top-p binding not found")
    return owner, fn


def install_witness(ops, torch, root):
    """Record actual CUDA dispatches with both masks, not just importability."""
    owner, original = binding(ops)
    source = inspect.getsourcefile(original)
    payload = Path(source).read_bytes() if source else b""
    meta = dict(
        source=source,
        sha256=hashlib.sha256(payload).hexdigest() if payload else None,
        qrita_source_marker=b"qrita" in payload.lower(),
        implementation="native_triton_top_k_top_p",
    )
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    by_pid = {}

    @functools.wraps(original)
    def wrapped(logits, k, p, *args, **kwargs):
        result = original(logits, k, p, *args, **kwargs)
        if k is not None and p is not None and logits.is_cuda and logits.dtype == torch.float32:
            pid = os.getpid()
            records = by_pid.setdefault(pid, set())
            phase_path = root / "phase.txt"
            phase = phase_path.read_text().strip() if phase_path.is_file() else "startup"
            key = (phase, tuple(logits.shape), bool(torch.cuda.is_current_stream_capturing()))
            if key not in records:
                records.add(key)
                write(root / f"worker_{pid}.json", dict(
                    **meta, pid=pid,
                    dispatches=[dict(phase=a, shape=list(b), captured=c)
                                for a,b,c in sorted(records)],
                ))
        return result

    owner.apply_top_k_top_p_triton = wrapped
    return owner, original


def register():
    global _installed
    root = os.getenv("LIGHTHEAD_QRITA_WITNESS_DIR")
    if not root or _installed:
        return
    if os.getenv("USE_LIGHTHEAD") != "0":
        raise RuntimeError("Qrita witness requires disabled LightHead")
    try:
        import torch
        from vllm.v1.sample.ops import topk_topp_sampler as ops
        install_witness(ops, torch, root)
        _installed = True
        print("[LightHead] untimed native Triton sampler witness armed", flush=True)
    except (ImportError, RuntimeError, OSError) as exc:
        # Do not turn a missing optional backend into a broken stock server.
        print(f"[LightHead] native Triton witness unavailable: {exc}", flush=True)
