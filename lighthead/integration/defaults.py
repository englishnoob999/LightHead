"""Shared, dependency-free defaults for benchmark and serving."""
import os

BASE_BITS=5
REFINEMENTS=3
DEFAULT_MAX_M=16
SERVING_MAX_M=32

# Public serving only; diagnostics/benchmarks can explicitly choose 0.
SERVING_FAST_DEFAULTS={
    'VLLM_USE_FLASHINFER_SAMPLER':'0',
    'LIGHTHEAD_SPEC_DRAFT':'1',
    'LIGHTHEAD_SPEC_SPARSE_UNION':'1',
    'LIGHTHEAD_TP2_DEVICE_FALLBACK':'1',
    'LIGHTHEAD_TP2_SPEC_DEVICE_FALLBACK':'1',
}


def spec_route_diagnostics_enabled(env=None):
    env=os.environ if env is None else env
    return any(env.get(key)=='1' for key in (
        'LIGHTHEAD_SPEC_ROUTE_DIAGNOSTICS','LIGHTHEAD_TP2_SPEC_DIAGNOSTICS',
        'LIGHTHEAD_SPEC_TARGET_SHADOW','LIGHTHEAD_SPEC_DRAFT_SHADOW',
        'LIGHTHEAD_SPEC_TIMING','LIGHTHEAD_TP2_SPEC_TIMING',
        'LIGHTHEAD_TP2_SPEC_DEVICE_PROFILE'))


def serving_recovery_min_bytes(peer_bytes,vocab,rows,*,speculative=False,softcap=False):
    # Conservative admission floor before allocating the replicated shard.
    # A shared FP32 filter, native outputs and (if used) softcap/spec
    # scratch plus guard space for captures and transient qualification.
    bytes_per_logit=12 if speculative or softcap else 8
    return peer_bytes+vocab*rows*bytes_per_logit+512*1024**2


def serving_default_base_bits(model_type,dtype,*,speculative=False):
    # Match the measured ordinary Gemma4 BF16 configuration. Other
    # architectures and every speculative route retain progressive INT5.
    return 7 if not speculative and model_type in ('gemma4','gemma4_text') and str(dtype) in ('bfloat16','torch.bfloat16') else BASE_BITS



BENCHMARK_MP_ENV='VLLM_ENABLE_V1_MULTIPROCESSING'
BENCHMARK_MP_HELP='Allow multiprocessing for throughput-only runs (independent token agreement may be non-reproducible)'


def benchmark_multiprocessing_override(allow=False):
    """Require an explicit reproducibility setting or a timing-only override."""
    value=os.getenv(BENCHMARK_MP_ENV)
    if value=='0':
        return False
    if not allow:
        actual='unset' if value is None else repr(value)
        raise ValueError(f'{BENCHMARK_MP_ENV} is {actual}. Set {BENCHMARK_MP_ENV}=0 '
                         '(export VLLM_ENABLE_V1_MULTIPROCESSING=0), or pass '
                         '--allow-multiprocessing for throughput-only measurement.')
    return True


TP1_RESCORE_MODES=('auto','native','direct_fused','direct_exact','direct_token')
TP2_QUERY_MODES=('direct_fused','direct_fused_global')


def validate_tp1_rescore(mode, *, tp, performance=True, speculative=False, split_bits=None, dtype=None):
    if mode not in TP1_RESCORE_MODES:
        raise ValueError('TP1 rescore mode must be auto, native, direct_fused, direct_exact or direct_token')
    eligible=(tp==1 and performance and not speculative and split_bits is None
              and dtype in (None,'auto','half','float16','torch.float16'))
    if mode=='auto':
        return 'auto' if eligible else 'native'
    if mode in ('direct_fused','direct_exact','direct_token') and not eligible:
        raise ValueError('TP1 direct rescore requires ordinary progressive FP16 performance mode')
    return mode


def exact_direct_shape(mode,m,*,fp16,softcap=False,signature_fallback=False):
    # The automatic route targets high-M ordinary FP16. Small shapes and
    # softcap keep the independently qualified Native path; softcap may
    # introduce ties below the raw top-k cutoff.
    return bool(mode in ('auto','direct_exact','direct_token') and fp16 and not softcap
                and not signature_fallback and (mode in ('direct_exact','direct_token') or m>=16))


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
        mode='direct_fused_global' if seed_mode=='native' else 'direct_fused'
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
