"""Ordinary performance compatibility and lightweight Native reference setup."""
import functools
import inspect
import json
import os
_reference_hooked=False
_reference_at_model_load=None
_rejection=None
REFERENCE_EXTENSION='lighthead.integration.runtime_compat.StockReferenceWorkerExtension'


def performance_compatibility(cfg):
    # API/projection compatibility is independent of the sampling algorithm.
    # Keep strict/audit release contracts; performance (including greedy spec)
    # qualifies the installed APIs instead of rejecting a release number.
    return bool(cfg.get('public_startup') and cfg.get('execution_mode')=='performance'
                and cfg.get('mode') in ('stock','speed')
                and not cfg.get('dev_full_audit'))


def relaxed_runtime(cfg):
    # Ordinary-only numerical/layout features (BF16, padding, softcap, etc.)
    # still need their own speculative implementations.
    return performance_compatibility(cfg) and not cfg.get('speculative_runtime')


def bf16_enabled(*,performance=False):
    return os.getenv('LIGHTHEAD_EXPERIMENTAL_BF16','1' if performance else '0')=='1'


def bf16_stock_precision_enabled():
    return os.getenv("LIGHTHEAD_EXPERIMENTAL_BF16_STOCK_PRECISION")=="1"


def prepare_serving_precision(torch,dtype,*,performance):
    """The opted-in ordinary BF16 and native MTP target paths require this setting.

    The experimental stock-precision policy leaves this setting unchanged;
    the Native qualification then rejects unsupported reduction schemes.
    Do not silently change any other precision or sampler option. Users
    wanting stock matmul precision may opt out and the Head stays stock.
    """
    if (performance and dtype==torch.bfloat16 and bf16_enabled(performance=True)
            and not bf16_stock_precision_enabled()
            and os.getenv('LIGHTHEAD_PRESERVE_MATMUL_PRECISION')!='1'
            and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        print('[LightHead] BF16: disabled reduced-precision matmul reduction in this worker (LIGHTHEAD_PRESERVE_MATMUL_PRECISION=1 to preserve stock settings)',flush=True)


def version_issue(version, *, relaxed):
    if relaxed or str(version).startswith('0.34.0'):
        return None
    return f'vLLM {version}: strict/legacy runtime requires vLLM 0.34.0'


def runner_api_issue(runner,sampler):
    expected={
        'GPUModelRunner.sample':('self','hidden_states','input_batch','grammar_output'),
        'Sampler.sample':('self','logits','expanded_idx_mapping','idx_mapping','idx_mapping_np','pos','input_ids','expanded_local_pos','seq_lens_upper_bound_np','return_logprobs'),
    }
    for cls,label in ((runner,'GPUModelRunner.sample'),(sampler,'Sampler.sample')):
        try:actual=tuple(inspect.signature(cls.sample).parameters)
        except (AttributeError,TypeError,ValueError):return f'missing or uninspectable {label}'
        if actual!=expected[label]:
            return f'{label} parameters={actual}; expected={expected[label]}'
    try:params=inspect.signature(runner.execute_model).parameters
    except (AttributeError,TypeError,ValueError):return 'missing or uninspectable GPUModelRunner.execute_model'
    if 'scheduler_output' not in params:return f'GPUModelRunner.execute_model parameters={tuple(params)}; missing scheduler_output'
    return None


def reject(reason):
    global _rejection
    _rejection=str(reason)
    print('[LightHead] Stock only: '+_rejection,flush=True)


def missing_hook_reason():
    return _rejection or 'plugin registration or runner API incompatible; inspect earlier LightHead startup log'


def configure_reference_sampler():
    """Configure the paired Native contract immediately before model loading."""
    global _reference_at_model_load
    import torch
    from vllm.v1.worker.gpu.sample import sampler,states
    from vllm.v1.sample.ops import topk_topp_sampler as fmod
    from .native_qualify_worker import precision

    # Keep the original PyTorch function intact, including on repeated model loads.
    native=fmod.apply_top_k_top_p_pytorch
    def pytorch_filter(logits,k,p,has_topp_only_rows=True):
        return native(logits,k,p,allow_cpu_sync=False)
    sampler.apply_top_k_top_p=pytorch_filter
    states.apply_top_k_top_p=pytorch_filter
    fmod.apply_top_k_top_p=pytorch_filter
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    if hasattr(torch.backends.cuda.matmul,'allow_fp16_accumulation'):
        torch.backends.cuda.matmul.allow_fp16_accumulation=False
    _reference_at_model_load=json.loads(json.dumps(precision(torch)))


def install_stock_reference():
    """Use the same load-time configuration as LightHead, with the stock Head."""
    global _reference_hooked
    if _reference_hooked:return
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    original=GPUModelRunner.load_model

    @functools.wraps(original)
    def load_model(self,*args,**kwargs):
        # vLLM initializes the worker between plugin registration and model
        # loading, and can overwrite precision settings during initialization.
        # Configure at the same lifecycle point as the live LightHead install.
        configure_reference_sampler()
        return original(self,*args,**kwargs)

    GPUModelRunner.load_model=load_model
    _reference_hooked=True
    print('[LightHead] Native reference: sampler and precision configured at model load',flush=True)


def reference_precision():
    """Settings observed at model load and at an untimed worker RPC."""
    if _reference_at_model_load is None:return None
    import torch
    from .native_qualify_worker import precision
    return dict(at_model_load=_reference_at_model_load,current=json.loads(json.dumps(precision(torch))))


class ReferencePrecisionWorkerExtension:
    def lighthead_reference_precision(self):
        return reference_precision()


class StockReferenceWorkerExtension(ReferencePrecisionWorkerExtension):
    def lighthead_stock_reference_ready(self):
        return dict(reference_installed=_reference_at_model_load is not None)


def reference_only_run(cfg,head_mode):
    a=cfg['settings']
    return (cfg['mode']=='stock' and head_mode=='performance'
            and not a.get('tp_profile') and not a.get('startup_diagnostics')
            and not a.get('audit_head'))


def reference_diagnostics(tp,head_mode,graph_memory):
    """Uninstrumented Head; do not claim qualification or fast coverage."""
    meta=dict(ready=True,mode='stock',reference='pytorch_native',
              reference_only=True,head_hook=False,execution_mode=head_mode,
              graph_memory=graph_memory,profile_enabled=False,paths=[],
              collective_graph_shapes=[])
    if tp==1:
        return dict(counts={},loaded=dict(lighthead_runtime=meta),quality=[],steps=0)
    return [dict(mode='stock',complete=False,rank=r,shapes={},counts={},bad=0,
                 meta=dict(meta,rank=r,tp=tp)) for r in range(tp)]
