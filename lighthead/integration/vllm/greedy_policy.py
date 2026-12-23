"""Select the token-only path separately for target and draft ablations."""
import os


def speculative_greedy_mode(role, *, compatible, fp16, mapped_draft, rows=None, env=None):
    """Strict and non-token-only paths retain the independently qualified Native route."""
    if role not in ('target','draft'):
        return 'native'
    env = os.environ if env is None else env
    mode=env.get('LIGHTHEAD_SPEC_'+role.upper()+'_MODE', 'auto')
    if mode not in ('auto','native','direct'):
        raise ValueError('LIGHTHEAD_SPEC_'+role.upper()+'_MODE must be auto, native or direct')
    if mode=='auto':
        # Target M=1 already has a single-query Native fast path. Draft M=1
        # deliberately uses the interval-only shortcut instead.
        mode='native' if role=='target' and rows==1 else 'direct'
    return mode if compatible and fp16 and (role=='target' or mapped_draft) else 'native'


def speculative_seed_mode(role, *, direct, env=None):
    """The indexed seed dot removes cross-query gather/GEMM for mapped draft."""
    env = os.environ if env is None else env
    mode=env.get('LIGHTHEAD_SPEC_DRAFT_SEED','rowwise')
    if role=='draft' and direct:
        if mode not in ('native','rowwise','rowwise_splitk'):
            raise ValueError('LIGHTHEAD_SPEC_DRAFT_SEED must be native, rowwise or rowwise_splitk')
        return mode
    return 'native'


def speculative_draft_seed_count(base, *, direct, env=None):
    """Greedy needs only a lower bound for rank one, not the sampler's K."""
    env=os.environ if env is None else env
    if not direct:
        return base
    count=int(env.get('LIGHTHEAD_SPEC_DRAFT_SEED_COUNT',str(min(base,8))))
    if not 1<=count<=256:
        raise ValueError('LIGHTHEAD_SPEC_DRAFT_SEED_COUNT must be 1..256')
    return count
