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
