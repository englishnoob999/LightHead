"""Startup-only Native discovery in a disposable CUDA process.

No vLLM engine, Humming graph, or user workload is created here. The serving
worker independently restores and checks every accepted descriptor against
its real model projection. Never run CUPTI/Kineto discovery in that worker.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def device_identity(torch, device):
    p = torch.cuda.get_device_properties(device)
    return dict(name=p.name, uuid=str(getattr(p, 'uuid', 'unknown')),
                cc=[p.major, p.minor], sms=p.multi_processor_count)


def precision(torch):
    mm = torch.backends.cuda.matmul
    return dict(tf32=mm.allow_tf32,
                fp16_reduced=mm.allow_fp16_reduced_precision_reduction,
                bf16_reduced=mm.allow_bf16_reduced_precision_reduction,
                fp16_accum=getattr(mm, 'allow_fp16_accumulation', None),
                matmul_precision=torch.get_float32_matmul_precision(),
                deterministic=torch.are_deterministic_algorithms_enabled(),
                warn_only=torch.is_deterministic_algorithms_warn_only_enabled())


def qualify_isolated(root, lib, w, requests, seed_count, probes, budget, algos, *, allow_signature_fallback=False):
    """One child per batch of missing shapes, no inherited CUDA context.

    The exact loaded FP16 shard is copied into a private temporary file, not
    reconstructed from a checkpoint. It is removed even if the child fails.
    The child returns records only, never device objects or live handles.
    """
    if not requests:
        return {}
    import torch
    from lighthead.native.lt_backend.lt import loaded_libraries
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    device = w.device.index
    if device is None:
        device = torch.cuda.current_device()
    if not w.is_cuda or w.dtype not in (torch.float16,torch.bfloat16) or not w.is_contiguous():
        raise ValueError('isolated qualification requires contiguous CUDA 16-bit floating weights')
    spec = dict(device=device, gpu=device_identity(torch, device),
                torch=str(torch.__version__), torch_git=str(torch.version.git_version),
                cuda=str(torch.version.cuda), precision=precision(torch),
                libraries=loaded_libraries(), lt_version=int(lib.lib.hs_version()),
                shape=list(w.shape), dtype=str(w.dtype), requests={str(m): list(caps) for m,caps in requests.items()},
                seed_count=seed_count, probes=probes, budget=budget, algos=algos,
                allow_signature_fallback=bool(allow_signature_fallback))
    spec = json.loads(json.dumps(spec))  # normalize tuple-valued precision flags
    with tempfile.TemporaryDirectory(prefix='native-discovery-', dir=root) as tmp:
        folder = Path(tmp)
        # Use a standalone CPU storage; never serialize a CUDA IPC handle or
        # an entire backing allocation for a sliced tensor.
        cpu = w.detach().to(device='cpu', copy=True).contiguous()
        torch.save(cpu, folder/'weight.pt'); del cpu
        (folder/'request.json').write_text(json.dumps(spec))
        torch.cuda.synchronize(w.device)
        torch.cuda.empty_cache()
        env = os.environ.copy()
        env.update(VLLM_PLUGINS='', LIGHTHEAD_ENABLED='0')
        print(f'[LightHead] isolated Native discovery M={sorted(requests)} device={device}', flush=True)
        # exec, not fork-based CUDA work; a fresh interpreter owns all CUPTI state.
        subprocess.run([sys.executable, '-u', '-m', __name__, str(folder)],
                       env=env, check=True, timeout=1800)
        response = json.loads((folder/'result.json').read_text())
        if response.get('complete') is not True or response.get('identity') != spec:
            raise RuntimeError('isolated Native qualification identity mismatch')
        records = response['records']
        if set(records) != set(spec['requests']):
            raise RuntimeError('isolated Native qualification missing shapes')
        return {int(m): q for m,q in records.items()}


def worker(folder):
    import torch
    import torch.nn.functional as F
    from lighthead.native.lt_backend.native import open_library, qualify
    from lighthead.native.lt_backend.lt import loaded_libraries
    from lighthead.integration.public_runtime import recoverable_native
    folder = Path(folder)
    spec = json.loads((folder/'request.json').read_text())
    torch.cuda.set_device(spec['device'])
    device = torch.device('cuda', spec['device'])
    if (device_identity(torch, device) != spec['gpu'] or str(torch.__version__) != spec['torch']
            or str(torch.version.git_version) != spec['torch_git'] or str(torch.version.cuda) != spec['cuda']):
        raise RuntimeError('isolated Native qualification GPU/Torch identity mismatch')
    p = spec['precision']; mm = torch.backends.cuda.matmul
    torch.set_float32_matmul_precision(p['matmul_precision'])
    mm.allow_tf32 = p['tf32']
    mm.allow_fp16_reduced_precision_reduction = (tuple(p['fp16_reduced']) if isinstance(p['fp16_reduced'], list) else p['fp16_reduced'])
    mm.allow_bf16_reduced_precision_reduction = (tuple(p['bf16_reduced']) if isinstance(p['bf16_reduced'], list) else p['bf16_reduced'])
    if p['fp16_accum'] is not None:
        mm.allow_fp16_accumulation = p['fp16_accum']
    torch.use_deterministic_algorithms(p['deterministic'], warn_only=p['warn_only'])
    if json.loads(json.dumps(precision(torch))) != p:
        raise RuntimeError('isolated Native qualification precision mismatch')
    with torch.inference_mode():
        cpu = torch.load(folder/'weight.pt', map_location='cpu', weights_only=True)
        if list(cpu.shape) != spec['shape'] or str(cpu.dtype) != spec['dtype'] or cpu.dtype not in (torch.float16,torch.bfloat16) or not cpu.is_contiguous():
            raise RuntimeError('isolated Native qualification weight layout mismatch')
        w = cpu.to(device); del cpu
        stock = lambda x: F.linear(x,w)
        stock(torch.zeros((1,w.shape[1]),device=device,dtype=w.dtype))
        torch.cuda.synchronize(device)
        lib = open_library(folder/'lt_build')
        if loaded_libraries() != spec['libraries'] or int(lib.lib.hs_version()) != spec['lt_version']:
            raise RuntimeError('isolated Native qualification cuBLAS identity mismatch')
        records = {}
        for sm,caps in spec['requests'].items():
            m = int(sm)
            try:
                b,q = qualify(lib,w,m,caps,spec['seed_count'],spec['probes'],stock,spec['budget'],spec['algos'],
                              allow_signature_fallback=spec.get('allow_signature_fallback',False))
            except RuntimeError as e:
                if not recoverable_native(e): raise
                print(f'[LightHead] isolated M={m} unavailable: {e}',flush=True)
                records[sm] = None
            else:
                b.close(); del b
                records[sm] = q
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
    (folder/'result.json').write_text(json.dumps(dict(complete=True,identity=spec,records=records)))


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('internal Native discovery worker requires a private request directory')
    worker(sys.argv[1])
