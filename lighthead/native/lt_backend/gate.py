"""Capacity geometry and audit evidence. Pure Python; no model-specific tables."""
from lighthead.native.audit_gate.gate import validated_caps as old_validated
from lighthead.integration.shape_policy import MAX_M,MAX_SPEC_M


def geometry(n,k,seed_count,m,limit=4096,*,speculative=False):
    # Geometric probe grid, not a claim about actual cuBLAS tile sizes.
    max_rows=MAX_SPEC_M if speculative else MAX_M
    if not (1<=k<=seed_count<=256 and 1<=m<=max_rows and m*seed_count<=n and 1<=limit<=4096):
        raise ValueError('invalid capacity geometry')
    hi=min(n,limit);lo=1<<(max(64,k)-1).bit_length()
    caps=set();c=lo
    while c<=hi:
        caps.add(c)
        if c+c//2<=hi:caps.add(c+c//2)
        c*=2
    if hi>=k:caps.add(hi)
    if not any(c>=m*seed_count for c in caps):raise ValueError('no seed capacity within limit')
    return sorted(caps)


def validated_caps(q,m,requested,seed_count,policy,*,seed_required=None,allow_signature_fallback=False):
    # Validate original qualification records without the old M*S filter.
    # seed_count=1 is only used to check records, then the seed shape is checked below.
    if policy!='all':raise RuntimeError('dynamic capacities requires all capacity policy')
    from .native_record import signature_fallback,validate_native_record
    if signature_fallback(q,allow_signature_fallback):
        validate_native_record(q,m,allow_signature_fallback=True)
        verified={r['capacity'] for r in q['records'] if r['qualified'] is True}
        if set(q['native'])!=verified:raise RuntimeError('native qualification record inconsistent')
        caps=sorted(verified.intersection(requested))
    else:
        caps=old_validated(q,m,requested,1,'all')
    need=m*seed_count if seed_required is None else seed_required
    if not any(c>=need for c in caps):return []
    return caps


def seed_capacity(caps,m,s):
    return next(c for c in sorted(caps) if c>=m*s)


def choose(required,caps,enabled=None):
    if required<0:return 0
    return next((c for c in sorted(caps) if c>=required and (enabled is None or c in enabled)),0)


def enabled_caps(caps,evidence,route0):
    # Exact audit deltas: only a branch with at least one successful fast sampling
    # step is eligible for cached speed. This is empirical, not a proof.
    if not isinstance(evidence,dict) or set(evidence)!={str(c) for c in caps}:
        raise RuntimeError('invalid per-capacity evidence keys')
    if any(type(v) is not int or v<0 for v in evidence.values()) or sum(evidence.values())!=route0:
        raise RuntimeError('capacity evidence does not match fast routes')
    return [c for c in caps if evidence[str(c)]>0]
