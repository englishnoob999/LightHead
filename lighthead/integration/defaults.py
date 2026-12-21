"""Shared, dependency-free defaults for benchmark and serving."""
import os

BASE_BITS=5
REFINEMENTS=3
DEFAULT_MAX_M=16


TP1_RESCORE_MODES=('native','direct_fused')
TP2_QUERY_MODES=('direct_fused','direct_fused_global')


def validate_tp1_rescore(mode, *, tp, performance=True, speculative=False, split_bits=None, dtype=None):
    if mode not in TP1_RESCORE_MODES:
        raise ValueError('TP1 rescore mode must be native or direct_fused')
    if mode=='direct_fused' and (tp!=1 or not performance or speculative or split_bits is not None
                                  or dtype not in (None,'auto','half','float16','torch.float16')):
        raise ValueError('TP1 direct_fused requires ordinary progressive FP16 performance mode')
    return mode


def tp2_query_defaults(tp, *, performance=True, speculative=False, split_bits=None,
                       diagnostic=False, fallback=None, mode=None, seed_mode='native'):
    """Resolve the shared query route and its native or rowwise seed projection."""
    eligible=tp==2 and performance and not speculative and split_bits is None
    # Historical disabled manifests used "legacy" as a placeholder.
    if fallback is False and mode=='legacy':
        mode=None
    if mode is not None and mode not in TP2_QUERY_MODES:
        raise ValueError('TP2 query mode must be direct_fused or direct_fused_global')
    if fallback is None:
        fallback=eligible or mode is not None
    if not fallback:
        if mode is not None:
            raise ValueError('TP2 query mode requires query fallback')
        return False,None
    if mode is None:
        mode='direct_fused_global' if diagnostic and seed_mode=='native' else 'direct_fused'
    return True,mode


def serving_query_defaults(tp, *, performance=True, speculative=False, diagnostic=False):
    flag=os.getenv('LIGHTHEAD_TP2_QUERY_FALLBACK')
    if flag not in (None,'0','1'):raise ValueError('LIGHTHEAD_TP2_QUERY_FALLBACK must be 0 or 1')
    return tp2_query_defaults(tp,performance=performance,speculative=speculative,
        split_bits=os.getenv('LIGHTHEAD_SPLIT_INT8_HIGH_BITS'),diagnostic=diagnostic,
        fallback=None if flag is None else flag=='1',mode=os.getenv('LIGHTHEAD_TP2_QUERY_MODE'),
        seed_mode=os.getenv('LIGHTHEAD_TP2_SEED_MODE','native'))


def resolve_dtype(dtype,config):
    """Match vLLM auto's normal FP32->FP16 and native BF16 choice."""
    if dtype not in (None,'auto'):return dtype
    from .vllm.contract import text_config
    text=text_config(config,performance=True)
    declared=text.get('dtype') or text.get('torch_dtype') or config.get('dtype') or config.get('torch_dtype')
    return 'bfloat16' if str(declared).lower().removeprefix('torch.') in ('bfloat16','bf16') else 'half'
