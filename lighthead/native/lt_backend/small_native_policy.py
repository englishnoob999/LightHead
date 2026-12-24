"""Small unresolved-only Native union capacity policy (no CUDA dependency).

Keep the original capture M and the full stock's opaque algorithm. Lower N
only after the same-M capacity is strictly qualified and freshly rechecked.
The final capacity remains mandatory; smaller probes are optional.
"""
import os


def enabled(env=None):
    value=(os.environ if env is None else env).get('LIGHTHEAD_TP1_SMALL_NATIVE','1')
    if value not in ('0','1'):
        raise ValueError('LIGHTHEAD_TP1_SMALL_NATIVE must be 0 or 1')
    return value=='1'


def optional_capacities(m,base,final,k,*,enabled=True):
    if not enabled:return ()
    # 64 covers the typical one-query 32-seed union; 128/256 cover a
    # few independent rows. Never replace or make a base cap optional.
    return tuple(c for c in (64,128,256) if max(m,k)<=c<final and c not in base)


def rescue_capacities(caps,final,k,*,enabled=True):
    if final not in caps:raise ValueError('final Native capacity is mandatory')
    if not enabled:return (final,)
    eligible=sorted(c for c in set(caps) if k<=c<final)
    # Use qualified small buckets; if no small probe qualifies, reuse the
    # existing seed bucket when smaller than final. Bound graph branching.
    return (*eligible[:3],final)


def choose_capacity(count,caps,*,valid=True):
    return next((c for c in caps if valid and 0<count<=c),0)
