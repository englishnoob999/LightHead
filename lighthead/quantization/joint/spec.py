"""fused residual variant + offline quantization and fixed qualified capacity knobs."""
import re
from lighthead.core.segmented.spec import parse_variant as base_parse, PLANES, q, timing_summary, pareto, segments, validate_counts
OBJECTIVES=('l2','norm15','norm2','weighted_l3','norm243','norm25','norm35','norm4','norm5','bound2','bound15','bound17')
DEFAULT=('int5_residual3:fused','int4_residual3:fused:weighted_l3:signed:cap1024','int4_residual3:fused:norm35:signed:cap1024','int4_residual3:fused:norm4:signed:cap1024','int4_residual3:fused:weighted_l3:signed:cap1024:jguard','int5_residual2:fused:weighted_l3:signed')

def parse_variant(s):
    parts=s.split(':'); keep=[parts[0]]; obj='l2'; signed=False; cap=0; qg=128; order='norm'; plane_obj='legacy'; joint='none'; jp=2.; seen=set()
    for t in parts[1:]:
        if t in OBJECTIVES: key='obj'; obj=t
        elif t=='signed':key='signed';signed=True
        elif re.fullmatch(r'cap(512|768|1024|1536|2048|3072|4096|6144|8192)',t):key='cap';cap=int(t[3:])
        elif t in ('qg64','qg128'):key='qg';qg=int(t[2:])
        elif t in ('onorm','ooriginal','orms','onorm_residual','oscale_damage'):key='order';order=t[1:]
        elif t in ('rnorm15','rnorm2','rweighted_l3','rnorm243','rnorm25','rnorm35','rnorm4','rnorm5'):key='plane';plane_obj=t[1:]
        elif t in ('jbalanced','jlate','jguard'):key='joint';joint=t
        elif t in ('jp2','jp3'):key='jp';jp=float(t[2:])
        else:keep.append(t);continue
        if key in seen:raise ValueError('duplicate '+key+' in '+s)
        seen.add(key)
    base=base_parse(':'.join(keep))
    if joint!='none' and not PLANES[base[1]]:raise ValueError('joint requires residual planes')
    if 'jp' in seen and joint=='none':raise ValueError('jp requires joint mode')
    return (*base,obj,signed,cap,qg,order,plane_obj,joint,jp)
