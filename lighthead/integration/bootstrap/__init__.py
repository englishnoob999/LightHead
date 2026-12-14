"""Opt-in vLLM plugin entry point. No hook unless explicitly configured."""
import os

def rn_assumptions_accepted(*, legacy_truthy=False):
    selected = os.getenv('USE_LIGHTHEAD')
    if selected is not None:
        return selected == '1'
    legacy = os.getenv('LIGHTHEAD_ACCEPT_RN_ASSUMPTIONS', '')
    if legacy_truthy:
        return legacy.strip().lower() in ('1', 'true', 'yes', 'on')
    return legacy == '1'

def public_enabled():
    """vLLM discovers installed plugins by default; explicit selection is opt-in."""
    selected = os.getenv('USE_LIGHTHEAD')
    if selected is not None:
        return selected == '1'
    enabled=os.getenv('LIGHTHEAD_ENABLED')
    if enabled is not None:
        return enabled=='1'
    return 'lighthead' in {p.strip() for p in os.getenv('VLLM_PLUGINS','').split(',')}


def register():
    if os.getenv('USE_LIGHTHEAD') == '0':
        return
    # Legacy research profile interface. All worker processes inherit the same path.
    if os.getenv('LIGHTHEAD_PLUGIN_CONFIG'):
        import json
        from pathlib import Path
        cfg_path=Path(os.environ['LIGHTHEAD_PLUGIN_CONFIG']).resolve()
        cfg=json.loads(cfg_path.read_text());kind='LIGHTHEAD_TP_CONFIG' if 'bench' in cfg and 'strategy' in cfg else 'LIGHTHEAD_RUNTIME_CONFIG'
        if cfg.get('mode')!='speed':raise RuntimeError('public plugin profile must be qualified speed mode')
        for k in ('LIGHTHEAD_TP_CONFIG','LIGHTHEAD_RUNTIME_CONFIG','LIGHTHEAD_CAPTURE_DIR'):
            if os.getenv(k) and (k!=kind or Path(os.environ[k]).resolve()!=cfg_path):raise RuntimeError('conflicting LightHead configuration')
        for k,v in {'LIGHTHEAD_BASE_MODE':'stock','LIGHTHEAD_EXPLICIT_DIAGNOSTICS':'1','VLLM_USE_FLASHINFER_SAMPLER':'0','LIGHTHEAD_FORCE_PYTORCH_SAMPLER':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8','VLLM_MARLIN_USE_ATOMIC_ADD':'0'}.items():
            if os.getenv(k)!=v:raise RuntimeError('use generated LightHead serve command: missing/mismatched '+k)
        os.environ[kind]=str(cfg_path)
        if kind=='LIGHTHEAD_RUNTIME_CONFIG':os.environ['LIGHTHEAD_DIAGNOSTICS_FILE']=str(Path(cfg['root'])/'runtime_diagnostics.json')
    if public_enabled() and not any(os.getenv(k) for k in ('LIGHTHEAD_RUNTIME_CONFIG','LIGHTHEAD_TP_CONFIG','LIGHTHEAD_CAPTURE_DIR')):
        from lighthead.integration.public_runtime import register as public_register
        public_register();return
    if not (os.getenv('LIGHTHEAD_RUNTIME_CONFIG') or os.getenv('LIGHTHEAD_CAPTURE_DIR') or os.getenv('LIGHTHEAD_TP_CONFIG')):return
    try:
        incompatible=('HS090_CONFIG','HS096_CONFIG','HS098_CONFIG','HS099_CONFIG','HS100_CONFIG','HS101_CONFIG','HS103_CONFIG','HS104_CONFIG','HS120_CONFIG','HS122_CONFIG','HS074_MODE','HS076_CAPTURE','HS088_PREFILL')
        if any(os.getenv(k) for k in incompatible):raise RuntimeError('LightHead cannot be combined with historical Head hooks')
        if os.getenv('LIGHTHEAD_TP_CONFIG'):
            if os.getenv('LIGHTHEAD_RUNTIME_CONFIG') or os.getenv('LIGHTHEAD_CAPTURE_DIR'):raise RuntimeError('TP2 must not combine with TP1 or capture hooks')
            from lighthead.integration.tensor_parallel.live import install
            install();return
        if os.getenv('LIGHTHEAD_CAPTURE_DIR'):
            if os.getenv('LIGHTHEAD_RUNTIME_CONFIG'):raise RuntimeError('capture must use stock only')
            from lighthead.integration.vllm.capture_hook import install
            install();return
        from .plugin import install
        install()
        from lighthead.integration.vllm.live import install as install_live
        install_live()
        if os.getenv('LIGHTHEAD_TRACE_FILE'):
            from lighthead.benchmarks.reproducibility.trace import install as trace
            trace()
    except Exception:
        import traceback
        print('LIGHTHEAD_FATAL: plugin installation failed',flush=True);traceback.print_exc();raise
