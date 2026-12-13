"""Baseline-only plugin: match the existing benchmark precision contract.
One-shot warmup dispatch witness; restore the original function before timing.
Never patch projection, sampling semantics, scheduler or graph configuration.
"""
import functools, hashlib, inspect, json, os
from pathlib import Path
_registered = False

def register():
    global _registered
    if _registered:
        return
    import torch, vllm
    from vllm.v1.sample.ops import topk_topp_sampler as ops
    from vllm.v1.worker.gpu.sample import sampler as sampler, states
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    if not str(vllm.__version__).startswith('0.34.0'):
        raise RuntimeError('Qrita comparison baseline requires vLLM 0.34.0')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    if hasattr(torch.backends.cuda.matmul, 'allow_fp16_accumulation'):
        torch.backends.cuda.matmul.allow_fp16_accumulation = False
    assert os.environ.get('LIGHTHEAD_FORCE_PYTORCH_SAMPLER') is None
    original = ops.apply_top_k_top_p_triton
    for module in (ops, sampler, states):
        f = getattr(module, 'apply_top_k_top_p', None)
        if f is not None and f is not ops.apply_top_k_top_p:
            raise RuntimeError('unexpected sampler alias: ' + module.__name__)
    if not ops.HAS_TRITON or 'Qrita' not in Path(inspect.getsourcefile(original)).read_text():
        raise RuntimeError('Qrita source/dispatch not found')
    root = Path(os.environ['LIGHTHEAD_QRITA_WITNESS_DIR'])
    pid = os.getpid()
    def emit(name, data):
        target = root / f'{name}.{pid}.json'
        tmp = target.with_suffix('.tmp')
        tmp.write_text(json.dumps(data, indent=2)+'\n')
        tmp.replace(target)
    emit('precision', dict(pid=pid,vllm=str(vllm.__version__),torch=str(torch.__version__),cuda=str(torch.version.cuda),
        tf32=torch.backends.cuda.matmul.allow_tf32,fp16_reduced=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        fp16_accum=getattr(torch.backends.cuda.matmul,'allow_fp16_accumulation',None),
        sampler_source=inspect.getsourcefile(sampler), runner_source=inspect.getsourcefile(GPUModelRunner),
        qrita_source=inspect.getsourcefile(original),qrita_sha256=hashlib.sha256(Path(inspect.getsourcefile(original)).read_bytes()).hexdigest()))
    @functools.wraps(original)
    def witness(logits, k, p, *args, **kwargs):
        out = original(logits, k, p, *args, **kwargs)
        if k is not None and p is not None and logits.is_cuda and (root/'armed').exists() and not torch.cuda.is_current_stream_capturing():
            stack = [f.frame.f_globals.get('__name__','') for f in inspect.stack(context=0)]
            if any(s.startswith('vllm.v1.worker.gpu.sample.') for s in stack):
                # No GPU-to-CPU tensor reads; this call is in untimed warmup.
                emit('qrita', dict(pid=pid,shape=list(logits.shape),dtype=str(logits.dtype),
                    stack=stack,top_k_present=True,top_p_present=True,restored=True,
                    source=inspect.getsourcefile(original)))
                ops.apply_top_k_top_p_triton = original
        return out
    ops.apply_top_k_top_p_triton = witness
    _registered = True
