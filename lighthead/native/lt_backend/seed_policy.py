"""Select row-local seed bounds only when final consumers re-evaluate seeds."""
import os

def performance_seed_mode(*, enabled, env=None):
    env=os.environ if env is None else env
    mode=env.get('LIGHTHEAD_SEED_MODE','auto')
    if mode not in ('native','auto','directed'):
        raise ValueError('LIGHTHEAD_SEED_MODE must be native, auto or directed')
    return mode if enabled else 'native'

def resolve_seed_mode(mode,m,*,snapshots=False,seed_rows=None):
    if mode not in ('native','auto','directed','rowwise','rowwise_splitk'):
        raise ValueError('unknown seed mode')
    # M1 qualified paths reuse native seed logits, and audit checks native bits.
    if snapshots or seed_rows is not None:
        return 'native' if mode in ('auto','directed') else mode
    if mode=='auto':
        return 'directed' if m>=8 else 'native'
    if mode=='directed' and m==1:
        return 'native'
    return mode

def directed_seed_tile(m,d,*,fp16,env=None):
    """Optional CTA grouping on high-M FP16 directed seed bounds.

    The grouped kernel intentionally uses the same 1D directed reduction as
    the original. Conservatively keep unusual large hidden dimensions and
    low-M latency-sensitive cases on the original native_rows kernel.
    """
    env=os.environ if env is None else env
    value=env.get('LIGHTHEAD_DIRECTED_SEED_TILE','1')
    if value not in ('1','2','4','auto'):
        raise ValueError('LIGHTHEAD_DIRECTED_SEED_TILE must be 1, 2, 4 or auto')
    if not fp16 or m<16 or d>8192:
        return 1
    if value=='auto':
        return 4 if d<=4096 else 2
    return min(int(value),4 if d<=4096 else 2)
