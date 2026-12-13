"""Fused residual experiment: CPU-only variant parsing and segment plans."""
import re
from lighthead.core.residual_base.spec import parse_variant as base_parse,PLANES,q,timing_summary,pareto
DEFAULT=('int5_residual2','int5_residual3','int5_residual2:fused','int5_residual3:fused','int5_residual3:tail','int5_residual3:front','int4_residual1then2','int4_residual1then2:fused','int4_residual3:fused','int4_residual3:tail')

def segments(policy,n):
    if policy=='fixed':return tuple((i,i+1) for i in range(n))
    if policy=='fused' and n>=2:return ((0,n),)
    if policy=='tail' and n==3:return ((0,1),(1,3))
    if policy=='front' and n==3:return ((0,2),(2,3))
    raise ValueError('unsupported segment plan')

def parse_variant(s):
    pieces=s.split(':');base=pieces.pop(0);b,m,c,t=base_parse(base)
    policy='fixed';group=256;seen_policy=False;seen_group=False
    for part in pieces:
        if part in ('fixed','fused','tail','front') and not seen_policy:
            policy=part;seen_policy=True
        elif re.fullmatch(r'g(32|64|128|256|512)',part) and not seen_group:
            group=int(part[1:]);seen_group=True
        else:raise ValueError('invalid variant suffix: '+s)
    seg=segments(policy,len(PLANES[m]))
    if t!=1 and (not seg or seg[0][1]!=1):raise ValueError('tile only for unfused first segment')
    return b,m,c,t,policy,group

def validate_counts(counts,n,segments_count):
    if len(counts)!=segments_count+1 or not counts or not 0<=counts[0]<=n:raise ValueError('invalid segment counts')
    if any(not 0<=b<=a for a,b in zip(counts,counts[1:])):raise ValueError('candidate count increased')
    return counts[-1]
