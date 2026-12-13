"""Shared packet geometry and independently bound rank configurations."""
import json
from pathlib import Path

def shared_capacity(grid,requested):
    return next((c for c in sorted(set(grid)) if c>=requested and c<=2048),None) or _fail()

def _fail():raise ValueError('no common capacity <=2048')

def load_rank_plan(path,head,asset_sha,variant,rank,ms,cfg):
    if not path:return {},{}
    from lighthead.tuning.runtime import identity,check_config
    from lighthead.native.precision.guard import fp32
    d=json.loads(Path(path).read_text())
    if d.get('schema')!='compact_tp2_plan' or d.get('complete') is not True or d.get('source')!='actual_tp2_capture':raise RuntimeError('invalid TP2 tuning plan')
    for key in ('variant','policy','seed_count','sampler','fp64_gumbel'):
        if d['settings'][key]!=cfg[key]:raise RuntimeError(f'TP2 tuning plan settings mismatch: {key}')
    if identity(head,asset_sha,variant)!=d['ranks'][str(rank)]['identity']:raise RuntimeError('rank tuning identity mismatch')
    configs={};caps={}
    for m in ms:
        z=d['shapes'][str(m)];r=z['ranks'][str(rank)]
        if r['holdout_bad']!=0 or r['holdout_batches']<1 or z['holdout_bad']!=0:raise RuntimeError('invalid TP2 holdout evidence')
        configs[str(m)]=r['config'];caps[str(m)]=z['cap'];check_config(head.layers[0],m,r['config'])
    return configs,caps


def capacity_for_m(m,maximum,adaptive=False,wire=0):
    """Conservative deterministic hint, not a tuned or certified optimum.
    Overflow uses existing exact Stock fallback. Both ranks bind the same value.
    """
    if not adaptive:return maximum
    return min(maximum,max(wire,256 if m<=2 else 512 if m<=8 else 1024))
