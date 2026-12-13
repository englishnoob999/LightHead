"""Exact-M startup shapes and bounded candidate geometry; no GPU dependency."""
MAX_M=64
MAX_SEED_UNION=2048

def shapes(max_m, explicit=None):
    if not 1<=max_m<=MAX_M: raise ValueError('max M must be 1..64')
    if explicit is None:
        return sorted(set(range(1,min(max_m,16)+1)) | {m for m in (32,64,max_m) if m<=max_m})
    if not explicit or any(type(m) is not int or not 1<=m<=MAX_M for m in explicit):
        raise ValueError('head shapes must be integers in 1..64')
    selected=sorted(set(m for m in explicit if m<=max_m))
    if not selected: raise ValueError('no configured Head shape within engine maximum')
    return selected

def geometry_ok(max_m, seed_count):
    return 1<=max_m<=MAX_M and 1<=seed_count<=256 and max_m*seed_count<=MAX_SEED_UNION
