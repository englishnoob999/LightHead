"""Stable joint quantization options plus opt-in two-tier capacity and qg32."""
import re
from lighthead.quantization.joint.spec import (parse_variant as old_parse, PLANES, q, timing_summary, pareto, segments, validate_counts)
DEFAULT=(
 'int4_residual3:fused:weighted_l3:signed:cap768:qg64',
 'int5_residual2:fused:weighted_l3:signed:cap512',
 'int4_residual2:fused:weighted_l3:signed:cap768:qg64:rescue4096',
 'int4_residual2:fused:weighted_l3:signed:cap512:qg64:rescue4096',
)
def parse_variant(s):
    from lighthead.quantization.ablation import split_variant
    s, _ = split_variant(s)
    base = re.fullmatch(r'progressive_int([3-7])(_one_residual|_two_residuals)?', s)
    if base:
        stages = {None:3,'_one_residual':1,'_two_residuals':2}[base[2]]
        policy = 'fixed' if stages==1 else 'fused'
        s = f'int{base[1]}_residual{stages}:{policy}:weighted_l3:signed'
    keep=[];rescue=0;small_group=False
    for t in s.split(':'):
        if re.fullmatch(r'rescue(768|1024|1536|2048|3072|4096|6144|8192)',t):
            if rescue:raise ValueError('duplicate rescue capacity')
            rescue=int(t[6:])
        elif t=='qg32':
            if small_group:raise ValueError('duplicate qg32')
            small_group=True
        else:keep.append(t)
    if small_group and any(t.startswith('qg') for t in keep):raise ValueError('duplicate quant group')
    z=list(old_parse(':'.join(keep)))
    if small_group:z[9]=32
    if rescue and (not z[8] or rescue<=z[8] or z[4]!='fused' or len(PLANES[z[1]]) not in (2,3)):
        raise ValueError('rescue requires explicit smaller cap and fused 2/3 residual planes')
    return (*z,rescue)

def route_for(count,small,large,valid=True,force=False):
    if not 0<small<large:raise ValueError('invalid capacities')
    if force or not valid or not 0<=count<=large:return 0
    return 1 if count<=small else 2
