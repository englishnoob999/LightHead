"""fused residual variant + offline quantization and fixed qualified capacity knobs."""
import re
from lighthead.core.segmented.spec import parse_variant as base_parse, PLANES, q, timing_summary, pareto, segments, validate_counts
OBJECTIVES=('l2','norm15','norm2','weighted_l3','norm243','bound2','bound15','bound17')
DEFAULT=('int5_residual3:fused','int4_residual3:fused','int4_residual3:fused:norm2','int4_residual3:fused:norm15','int4_residual3:fused:weighted_l3','int4_residual3:fused:norm243','int4_residual3:fused:bound2','int4_residual3:fused:bound15','int4_residual3:fused:bound17','int4_residual3:fused:norm2:signed')

def parse_variant(s):
    parts=s.split(':'); keep=[parts[0]]; obj='l2'; signed=False; cap=0; qg=128; order='norm'; plane_obj='legacy'; seen=set()
    for t in parts[1:]:
        if t in OBJECTIVES: key='obj'; obj=t
        elif t=='signed':key='signed';signed=True
        elif re.fullmatch(r'cap(512|768|1024|1536|2048|3072|4096|6144|8192)',t):key='cap';cap=int(t[3:])
        elif t in ('qg64','qg128'):key='qg';qg=int(t[2:])
        elif t in ('onorm','ooriginal','orms','onorm_residual','oscale_damage'):key='order';order=t[1:]
        elif t in ('rnorm15','rweighted_l3','rnorm243'):key='plane';plane_obj=t[1:]
        else:keep.append(t);continue
        if key in seen:raise ValueError('duplicate '+key+' in '+s)
        seen.add(key)
    return (*base_parse(':'.join(keep)),obj,signed,cap,qg,order,plane_obj)
