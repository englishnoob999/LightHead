"""Untimed dispatch witness and unmodified vLLM Qrita baseline (TP1 offline).

No installed plugin, sampler substitution, or witness in measured generation.
The controlled precision/engine settings match the PyTorch reference arm.
"""
import functools
import hashlib
import inspect
import os
from pathlib import Path
import sys

from lighthead.utils.common import read, write


class DispatchWitness:
    def __init__(self, ops, torch):
        self.torch = torch
        # Older releases import the Triton function directly. Newer releases
        # call it through the topk_topp_triton module. Patch the actual dispatch
        # binding (not a potentially stale re-export), and prove real use below.
        dispatch = getattr(ops, 'apply_top_k_top_p', None)
        names = getattr(getattr(dispatch, '__code__', None), 'co_names', ())
        nested = getattr(ops, 'topk_topp_triton', None)
        self.ops = nested if nested is not None and ('topk_topp_triton' in names or
            not callable(getattr(ops, 'apply_top_k_top_p_triton', None))) else ops
        self.original = getattr(self.ops, 'apply_top_k_top_p_triton', None)
        if not getattr(ops, 'HAS_TRITON', False) or not callable(self.original):
            raise RuntimeError('vLLM Qrita Triton implementation not found')
        source = inspect.getsourcefile(self.original)
        if source is None:
            raise RuntimeError('vLLM Qrita Triton source unavailable')
        self.source = Path(source)
        # Vendor builds may omit the paper attribution from the source.
        # The name is informational, not an execution/compatibility gate.
        self.qrita_source_marker = 'qrita' in self.source.read_text().lower()
        if not self.qrita_source_marker:
            print('[LightHead] Native Triton top-k/top-p comparison; Qrita attribution absent in installed source',flush=True)
        self.records = set()
        self.phase = 'startup'

        @functools.wraps(self.original)
        def wrapped(logits, k, p, *args, **kwargs):
            out = self.original(logits, k, p, *args, **kwargs)
            if k is not None and p is not None and logits.is_cuda and logits.dtype == torch.float32:
                frame = sys._getframe(1)
                while frame is not None:
                    if frame.f_globals.get('__name__', '').startswith('vllm.v1.worker.gpu.sample.'):
                        self.records.add((self.phase, tuple(logits.shape), bool(torch.cuda.is_current_stream_capturing())))
                        break
                    frame = frame.f_back
            return out
        self.wrapped = wrapped

    def arm(self, phase):
        if self.ops.apply_top_k_top_p_triton not in (self.original, self.wrapped):
            raise RuntimeError('unexpected Qrita function replacement')
        self.phase = phase
        self.ops.apply_top_k_top_p_triton = self.wrapped

    def restore(self):
        if self.ops.apply_top_k_top_p_triton is not self.wrapped:
            raise RuntimeError('Qrita witness unexpectedly replaced')
        self.ops.apply_top_k_top_p_triton = self.original

    def restore_if_armed(self):
        # Cleanup uses the same resolved owner as arm/restore, including
        # module-qualified dispatch that has no flat sampler re-export.
        if self.ops.apply_top_k_top_p_triton is self.wrapped:
            self.restore()

    def evidence(self, c, vocab):
        phase = f'warmup_c{c}'
        # A graph replay does not call Python. Accept actual warmup dispatch or
        # a captured full-vocabulary sampler for this exact batch shape.
        rows = [dict(phase=p, shape=list(s), captured=g) for p,s,g in sorted(self.records)
                if len(s)==2 and s[1]==vocab and (p==phase or (g and s[0]==c))]
        if not rows or self.ops.apply_top_k_top_p_triton is not self.original:
            raise RuntimeError(f'Qrita dispatch not witnessed for C={c}; no Qrita timing reported')
        return dict(confirmed=True, restored_before_timing=True, source=str(self.source),
                    sha256=hashlib.sha256(self.source.read_bytes()).hexdigest(),
                    implementation='native_triton_top_k_top_p',
                    qrita_source_marker=self.qrita_source_marker,dispatches=rows)


def worker(cfg):
    from lighthead.integration.public_runtime import VERIFICATION_ENV
    from lighthead.integration.vllm.offline import engine_args
    from .serving_eval import evaluate_case
    a=cfg['settings'];root=Path(cfg['root'])
    if a['tp']!=1 or os.getenv('VLLM_ENABLE_V1_MULTIPROCESSING')!='0' or not cfg.get('timed_benchmark') or cfg.get('trace') or cfg.get('verification'):
        raise ValueError('Qrita comparison requires TP1, VLLM_ENABLE_V1_MULTIPROCESSING=0, timed offline benchmark')
    if not 0<a['top_p']<1 or a['sample_k']<=0:raise ValueError('Qrita comparison requires active top-k and top-p')
    for k in list(os.environ):
        if k.startswith(('LIGHTHEAD_', 'HS')) or k in ('VLLM_BATCH_INVARIANT','VLLM_USE_V2_MODEL_RUNNER','VLLM_HUMMING_INPUT_QUANT_CONFIG'):
            os.environ.pop(k,None)
    os.environ.update(VERIFICATION_ENV)
    os.environ.update(VLLM_PLUGINS='',LIGHTHEAD_ENABLED='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_WORKER_MULTIPROC_METHOD='spawn')
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.sample.ops import topk_topp_sampler as ops
    from vllm.v1.worker.gpu.sample import sampler, states
    if torch.cuda.device_count()!=1:
        raise RuntimeError('Qrita comparison requires one visible GPU')
    # Release numbers cannot establish whether Qrita is available. The
    # installed dispatch ABI, source and untimed full-vocabulary witness do.
    print(f'[LightHead] Qrita comparison on installed vLLM {vllm.__version__}',flush=True)
    for mod in (sampler,states):
        if getattr(mod,'apply_top_k_top_p',ops.apply_top_k_top_p) is not ops.apply_top_k_top_p:
            raise RuntimeError('unexpected vLLM sampler alias: '+mod.__name__)
    mm=torch.backends.cuda.matmul
    mm.allow_tf32=False;mm.allow_fp16_reduced_precision_reduction=False;mm.allow_bf16_reduced_precision_reduction=False
    if hasattr(mm,'allow_fp16_accumulation'):mm.allow_fp16_accumulation=False
    kw=engine_args(a,1);fields=EngineArgs.__dataclass_fields__
    if 'language_model_only' not in fields:kw.pop('language_model_only',None)
    if 'enable_batch_sharded_sampling' in fields:kw['enable_batch_sharded_sampling']=False
    if 'enable_flashinfer_autotune' in fields:kw['enable_flashinfer_autotune']=False
    elif 'disable_flashinfer_autotune' in fields:kw['disable_flashinfer_autotune']=True
    witness=DispatchWitness(ops,torch);witness.arm('startup')
    write(root/'engine_args.json',kw)
    try:llm=LLM(**kw)
    finally:witness.restore()
    vocab=int(llm.llm_engine.model_config.get_vocab_size())
    # No LightHead worker extension or runtime hooks are loaded in this arm.
    for path in cfg.get('cases') or [None]:
        case=read(path) if path else cfg; ca=case['settings'];cr=Path(case['root']);c=ca['concurrency']
        if case['mode']!='qrita' or ca['tp']!=1 or ca['concurrency']>a['concurrency'] or not case.get('timed_benchmark'):
            raise ValueError('invalid Qrita case')
        write(cr/'engine_args.json',kw)
        def progress(msg):
            if msg.startswith('Warmup '):witness.arm(f'warmup_c{c}')
            if case.get('show_progress'):print('[generation stage] qrita: '+msg,flush=True)
        def flush(reset=False):
            if reset:
                witness.restore();write(cr/'qrita_evidence.json',witness.evidence(c,vocab))
            # Same synchronization boundary as the existing reference arm;
            # no diagnostic calls or witnesses inside timed generation.
            torch.cuda.synchronize()
            return {'counts':{},'loaded':{'lighthead_runtime':{'reference':'qrita','mode':'qrita','ready':True}}}
        try:
            evaluate_case(case,llm,SamplingParams,kw,flush,[],[],[],root,progress)
        finally:
            witness.restore_if_armed()
        result=read(cr/'result.json');result.update(sampler='qrita' if witness.qrita_source_marker else 'native_triton_top_k_top_p',
                      qrita_dispatch_confirmed=True);write(cr/'result.json',result)
