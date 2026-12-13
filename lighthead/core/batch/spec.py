"""CPU-only route specification. No fixed Qwen-specific capacity policy."""
from lighthead.core.variant.spec import parse_variant
DEFAULT=('int4_residual3:fused:weighted_l3:signed:qg64','int5_residual2:fused:weighted_l3:signed')
MODES=('union','individual','individual_min','auto')

def validate_variant(s):
    z=parse_variant(s)
    if z[4]!='fused' or z[1] not in ('residual2','residual3','residual1then2','residual2then1') or z[3]!=1 or z[8] or z[14]:
        raise ValueError('batched prototype needs fused 2/3 planes, no M1 cap/rescue/tile')
    return z

def choose_capacity(count,qualified):
    if count<0:return None
    return next((c for c in sorted(set(qualified)) if count<=c),None)

def choose_route(counts,union_count,qualified,mode):
    if mode not in MODES:raise ValueError(mode)
    if not counts or any(c<0 for c in counts) or not max(counts)<=union_count<=sum(counts):return 'stock',[]
    u=choose_capacity(union_count,qualified);p=[choose_capacity(c,qualified) for c in counts]
    if mode=='union':return ('union',[u]) if u is not None else ('stock',[])
    if mode in ('individual','individual_min'):return ('individual',p) if None not in p else ('stock',[])
    if u is not None and (None in p or u<=sum(p)):return 'union',[u]
    return ('individual',p) if None not in p else ('stock',[])


def windows(m,compute_m):
    if not 1<=compute_m<=m:raise ValueError('invalid compute M')
    return [(min(start,m-compute_m),min(start,m-compute_m)+compute_m) for start in range(0,m,compute_m)]

def token_window(m,compute_m,i):
    if not 0<=i<m or not 1<=compute_m<=m:raise ValueError('invalid token window')
    start=min((i//compute_m)*compute_m,m-compute_m)
    return start,i-start

def individual_shapes(records,m,minimize):
    result={}
    for r in records:
        if not r['qualified'] or (not minimize and r['compute_m']!=m):continue
        cap,cm=r['capacity'],r['compute_m']
        result[cap]=min(result.get(cap,m),cm)
    return dict(sorted(result.items()))
