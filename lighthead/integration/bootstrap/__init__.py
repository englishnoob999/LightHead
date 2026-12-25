"""Opt-in vLLM plugin entry point. No hook unless explicitly configured."""
import os

def periodic_diagnostics_enabled():
    """Only an actual output sink opts into periodic GPU stat snapshots.

    Explicit diagnostic RPCs remain available with or without a sink and
    never opt the timed generation loop into asynchronous snapshots.
    """
    return bool(os.getenv('LIGHTHEAD_DIAGNOSTICS_FILE')) and os.getenv('LIGHTHEAD_EXPLICIT_DIAGNOSTICS')!='1'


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
        if os.getenv('LIGHTHEAD_QRITA_WITNESS_DIR'):
            from lighthead.research.qrita_serving import register as witness_register
            witness_register()
        if os.getenv('LIGHTHEAD_DECODE_PROFILE_DIR'):
            from lighthead.research.decode_profile_hook import register as profile_register
            profile_register()
        return
    if any(os.getenv(k) for k in ('LIGHTHEAD_PLUGIN_CONFIG', 'LIGHTHEAD_RUNTIME_CONFIG', 'LIGHTHEAD_TP_CONFIG', 'LIGHTHEAD_TRACE_FILE')):
        raise RuntimeError('Legacy LightHead profiles were removed; use USE_LIGHTHEAD=1 with vllm serve or scripts/benchmark_speed.py')
    if os.getenv('LIGHTHEAD_CAPTURE_DIR'):
        incompatible=('HS090_CONFIG','HS096_CONFIG','HS098_CONFIG','HS099_CONFIG','HS100_CONFIG','HS101_CONFIG','HS103_CONFIG','HS104_CONFIG','HS120_CONFIG','HS122_CONFIG','HS074_MODE','HS076_CAPTURE','HS088_PREFILL')
        if any(os.getenv(k) for k in incompatible):
            raise RuntimeError('LightHead cannot be combined with historical Head hooks')
        from lighthead.integration.vllm.capture_hook import install
        install()
    elif public_enabled():
        from lighthead.integration.public_runtime import register as public_register
        public_register()
        if os.getenv('LIGHTHEAD_DECODE_PROFILE_DIR'):
            from lighthead.research.decode_profile_hook import register as profile_register
            profile_register()
