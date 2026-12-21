"""Conservative TP2 contract. No model-specific capacity table."""
def geometry(c, *, performance=False):
    from lighthead.integration.vllm.contract import validate_config
    n,d=validate_config(c,performance=performance)
    if n%128:raise ValueError('TP2 requires real vocabulary shards aligned to 64 rows')
    return n,d,n//2

def choose_cap(caps,m,seed_count,requested):
    caps=sorted(set(caps));seed=next((v for v in caps if v>=m*seed_count),None)
    cap=next((v for v in caps if v>=requested),None)
    if seed is None or cap is None:raise ValueError('no qualified seed/final capacity')
    return seed,cap

