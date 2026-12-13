"""Pure-Python dispatch planning; a plan is a performance hint, not a certificate."""
import json
from pathlib import Path
from lighthead.utils.common import sha
SCHEMA=1
MODES=('dynamic_if','shared_if','fixed_capacity')
FIELDS=('variant','bound_group','ctas','warps','pipeline','seed_backend','policy','seed_count','sample_k','top_p','temperature','lt_workspace_mib','lt_full_algos')

def options(caps,active):
    caps=sorted(set(caps));active=sorted(set(active))
    if not active or not set(active)<=set(caps):raise ValueError('invalid capacity list')
    rows=[dict(mode='dynamic_if',caps=active),dict(mode='shared_if',caps=active)]
    # Include one larger qualified bucket for outliers in regrouped capture.
    bigger=next((c for c in caps if c>active[-1]),None)
    if bigger is not None:rows.append(dict(mode='shared_if',caps=active+[bigger]))
    rows.extend(dict(mode='fixed_capacity',caps=[c]) for c in active+([bigger] if bigger else []))
    return rows

def check_choice(choice,caps):
    mode=choice.get('mode');cs=choice.get('caps')
    if mode not in MODES or not isinstance(cs,list) or not cs or any(type(c) is not int for c in cs) or sorted(set(cs))!=cs or not set(cs)<=set(caps) or (mode=='fixed_capacity' and len(cs)!=1):raise RuntimeError('dispatch choice not freshly native-qualified')
    return mode,cs

def node_count(mode,caps):
    k=len(caps)
    return 5 if k==1 else (3*k+4 if mode=='dynamic_if' else k+4)

def select(times,min_gain):
    if 0 not in times:raise RuntimeError('baseline failed')
    i=min(times,key=lambda k:(times[k],k))
    return i if times[i]<times[0]*(1-min_gain) else 0

def make_path(mode,head,x,caps,*a,enabled,**kw):
    check_choice(dict(mode=mode,caps=list(enabled)),caps)
    from lighthead.native.lt_backend.path import DynamicCapacityPath
    if kw.get('dynamic'):
        from lighthead.native.lt_backend.serving_path import DynamicServingPath
        cls=DynamicServingPath
    elif mode=='shared_if' and len(enabled)>1:
        from .path import SharedConditionalPath
        cls=SharedConditionalPath
    else:cls=DynamicCapacityPath
    return cls(head,x,caps,*a,enabled=enabled,**kw)

def settings(a):
    from lighthead.sampling.policy import f32
    z={k:getattr(a,k) for k in FIELDS};z['top_p']=f32(z['top_p']);z['temperature']=f32(z['temperature']);return z

def live_settings(cfg):
    return {**{k:cfg[k] for k in FIELDS if k not in ('sample_k','top_p','temperature')},'sample_k':cfg['sampler']['k'],'top_p':cfg['sampler']['p'],'temperature':cfg['sampler']['temperature']}

def load_dispatch(path,tuning_sha,asset_sha,opts,ms,hardware=None):
    z=json.loads(Path(path).read_text())
    if z.get('schema')!=SCHEMA or z.get('complete') is not True or z.get('source')!='captured_rows_regrouped' or z.get('tuning_sha')!=tuning_sha or z.get('asset_sha')!=asset_sha or z.get('settings')!=opts:raise RuntimeError('dispatch plan identity/settings mismatch; rerun standalone evaluation')
    if hardware is not None and z.get('hardware')!=hardware:raise RuntimeError('dispatch GPU/software identity changed; rebuild plan')
    for m in ms:
        r=z['shapes'][str(m)]
        if r.get('audit_bad')!=0 or r.get('forced_fallback_ok') is not True or r.get('holdout_batches',0)<1:raise RuntimeError('dispatch plan missing heldout evidence')
        check_choice(r['choice'],r['native'])
    return {str(m):z['shapes'][str(m)]['choice'] for m in ms}
