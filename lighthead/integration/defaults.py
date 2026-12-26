"""Shared, dependency-free defaults for benchmark and serving."""
import os

BASE_BITS=5
REFINEMENTS=3
DEFAULT_MAX_M=16
SERVING_MAX_M=32

# Public serving only; diagnostics/benchmarks can explicitly choose 0.
SERVING_FAST_DEFAULTS={
    'VLLM_USE_FLASHINFER_SAMPLER':'0',
    'LIGHTHEAD_SPEC_SPARSE_UNION':'1',
    'LIGHTHEAD_TP2_DEVICE_FALLBACK':'1',
    'LIGHTHEAD_TP2_SPEC_DEVICE_FALLBACK':'1',
}


def serving_recovery_min_bytes(peer_bytes,vocab,rows,*,speculative=False,softcap=False):
    # Conservative admission floor before allocating the replicated shard.
    # A shared FP32 filter, native outputs and (if used) softcap/spec
    # scratch plus guard space for captures and transient qualification.
    bytes_per_logit=12 if speculative or softcap else 8
    return peer_bytes+vocab*rows*bytes_per_logit+512*1024**2


# The four measured route options and their existing explicit ablation CLI.
# Keeping these in one place prevents the final matrix and public serving from
# drifting. Only the final matrix opts into these through its explicit flags.
MEASURED_ROUTE_ENV={
    '--tp1-radix-cutoff':'LIGHTHEAD_EXPERIMENTAL_TP1_RADIX_CUTOFF',
    '--tp2-dense-topk-triton':'LIGHTHEAD_EXPERIMENTAL_TP2_DENSE_TOPK_TRITON',
    '--bf16-stock-precision':'LIGHTHEAD_EXPERIMENTAL_BF16_STOCK_PRECISION',
    '--tp2-explicit-dense-lt':'LIGHTHEAD_EXPERIMENTAL_TP2_EXPLICIT_DENSE_LT',
}
MTP_TARGET_ENV='LIGHTHEAD_EXPERIMENTAL_MTP_TARGET'
MTP_METHODS=('mtp','qwen3_5_mtp','qwen4_exp_mtp')
ACCELERATED_DRAFT_METHODS=('eagle3','draft_model')


def resolve_serving_draft_default(spec_method,env=None):
    """Resolve in the actual worker, after the speculative method is known.

    Never put a method-agnostic draft default into the API/engine parent's
    environment: workers inherit it and cannot distinguish it from an
    explicit request. MTP has no accelerated EAGLE-style draft consumer.
    """
    env=os.environ if env is None else env
    if spec_method in MTP_METHODS:
        env['LIGHTHEAD_SPEC_DRAFT']='0'
    elif spec_method in ACCELERATED_DRAFT_METHODS:
        env.setdefault('LIGHTHEAD_SPEC_DRAFT','1')


def measured_route_flags(tp,dtype,*,speculative=False):
    """Exact final Qwen matrix flag order (also stored in resume manifests)."""
    dtype=str(dtype).removeprefix('torch.')
    flags=[]
    if tp==2:
        if speculative:
            flags.append('--tp2-spec-device-fallback')
            if dtype=='bfloat16':flags.append('--bf16-stock-precision')
        else:
            flags.extend(('--tp2-device-fallback','--tp2-dense-topk-triton'))
            if dtype=='bfloat16':
                flags.extend(('--bf16-stock-precision','--tp2-explicit-dense-lt'))
    elif tp==1 and not speculative and dtype in ('half','float16'):
        flags.append('--tp1-radix-cutoff')
    return flags


def serving_spec_max_m(width,requests,seed_count,*,max_rows=128,seed_union=4096):
    return min(max_rows,width*min(requests,SERVING_MAX_M),seed_union//max(1,seed_count))


def serving_preset_snapshot(cfg,tp,*,spec_method=None,env=None):
    """Normalize effective configuration across explicit and automatic sources."""
    env=os.environ if env is None else env
    on=lambda k,d='0':env.get(k,d)=='1'
    result=dict(tp=tp,variant=cfg['variant'],shapes=list(cfg['batch_sizes']),
        speculative_method=spec_method,mode=cfg.get('execution_mode'),
        pad_m=bool(cfg.get('pad_m')),graph_memory=cfg.get('graph_memory'),
        sampler=cfg.get('sampler'),seed_count=cfg.get('seed_count'),
        bf16_stock_precision_active=bool(cfg.get('bf16_stock_precision')),
        optimizations={flag:on(key) for flag,key in MEASURED_ROUTE_ENV.items()},
        mtp_target=on(MTP_TARGET_ENV),flashinfer_sampler=on('VLLM_USE_FLASHINFER_SAMPLER'))
    if spec_method is None:
        result.update(query_mode=cfg.get('tp2_query_mode','off'),
                      device_fallback=tp==2 and on('LIGHTHEAD_TP2_DEVICE_FALLBACK'))
    else:
        result.update(draft=spec_method in ACCELERATED_DRAFT_METHODS and on('LIGHTHEAD_SPEC_DRAFT','1'),
            draft_mode=env.get('LIGHTHEAD_TP2_SPEC_DRAFT_MODE','native') if tp==2 else None,
            target_sampling=env.get('LIGHTHEAD_SPEC_TARGET_SAMPLING','stochastic'),
            target_k=int(env.get('LIGHTHEAD_SPEC_TARGET_TOP_K',str(min(20,cfg.get('seed_count',32))))),
            sparse_union=on('LIGHTHEAD_SPEC_SPARSE_UNION','1'),
            spec_device_fallback=tp==2 and on('LIGHTHEAD_TP2_SPEC_DEVICE_FALLBACK'),
            spec_global_cutoff=tp==2 and on('LIGHTHEAD_TP2_SPEC_GLOBAL_CUTOFF','1'))
    return result


def serving_default_base_bits(model_type,dtype,*,speculative=False):
    # The final Qwen4 BF16 plain path, like ordinary Gemma4, uses INT7.
    # BF16 MTP is handled by its own independently qualified path.
    return 7 if not speculative and (
        model_type in ('gemma4','gemma4_text') or str(model_type).startswith('qwen4')
    ) and str(dtype) in ('bfloat16','torch.bfloat16') else BASE_BITS


def apply_measured_serving_defaults(model_type,dtype,tp,*,spec_method=None,env=None):
    """Apply final-matrix choices to the measured Qwen families only.

    Return the automatically selected flags, distinct from explicit overrides,
    for fail-closed optional startup qualification. Caller restricts this to
    normal performance serving; never use it for developer reference audits.
    The actual worker dtype and speculative method, not a checkpoint name,
    determine the route. Unknown models retain the existing legacy defaults.
    """
    env=os.environ if env is None else env
    resolve_serving_draft_default(spec_method,env)
    is_qwen=str(model_type).startswith(('qwen3','qwen4'))
    dtype=str(dtype).removeprefix('torch.')
    bf16_qwen4=dtype=='bfloat16' and str(model_type).startswith('qwen4')
    if not is_qwen or tp not in (1,2) or not (dtype in ('half','float16') or bf16_qwen4):
        return ()
    if env.get('LIGHTHEAD_SPLIT_INT8_HIGH_BITS') is not None:return ()
    speculative=spec_method is not None
    if bf16_qwen4 and speculative and spec_method not in MTP_METHODS:return ()
    auto=[]
    for flag in measured_route_flags(tp,dtype,speculative=speculative):
        key=MEASURED_ROUTE_ENV.get(flag)
        if key is None or key in env:continue
        if flag in ('--tp2-dense-topk-triton','--tp2-explicit-dense-lt') and (
                env.get('LIGHTHEAD_TP2_QUERY_FALLBACK')=='0'
                or env.get('LIGHTHEAD_TP2_DEVICE_FALLBACK')=='0'
                or env.get('LIGHTHEAD_TP2_SERVING_PROFILE')=='1'):
            continue
        if flag=='--tp2-explicit-dense-lt' and env.get(MEASURED_ROUTE_ENV['--bf16-stock-precision'])!='1':
            continue
        env[key]='1';auto.append(key)
    if spec_method in MTP_METHODS:
        if MTP_TARGET_ENV not in env:
            env[MTP_TARGET_ENV]='1';auto.append(MTP_TARGET_ENV)
    return tuple(auto)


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
