"""Local trusted persistent per-M audit/qualification cache. No torch dependency."""
import hashlib,json,os
from pathlib import Path
from lighthead.integration.graph_runtime.dispatch_cache import atomic_json
from lighthead.native.audit_gate.gate import qualified_ms
from .gate import validated_caps,enabled_caps

SCHEMA=1
RUNTIME={'mode','root','audit_file','cache_dir','refresh_qualification','audit_min_batches','batch_sizes','offline_bench'}

def identity_config(cfg):
    return {k:v for k,v in cfg.items() if k not in RUNTIME}

def key_digest(key):
    return hashlib.sha256(json.dumps(key,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def cache_path(root,key,m):
    if type(m) is not int or not 1<=m<=64:raise ValueError('invalid M')
    return Path(root)/key_digest(key)/f'm{m:02d}.json'

def validate(entry,key,m,cfg):
    if entry.get('schema')!=SCHEMA or entry.get('complete') is not True or entry.get('fingerprint')!=key or entry.get('m')!=m:
        raise RuntimeError('LightHead runtime cache identity/schema mismatch')
    e=entry.get('c1_trace_evidence')
    alternative=(m==1 and cfg.get('multimodel_support') is True and isinstance(e,dict) and e.get('kind')=='qwen3_moe_c1_hidden_diff' and type(e.get('stock_hidden_diffs')) is int and e['stock_hidden_diffs']>0 and isinstance(e.get('shadow_checked'),dict) and type(e['shadow_checked'].get('audit')) is int and e['shadow_checked']['audit']>0)
    if entry.get('audit_bad')!=0 or (entry.get('paired_c1_ok') is not True and not alternative):
        raise RuntimeError('LightHead runtime cache audit not clean')
    z=entry['audit'];minimum=cfg.get('audit_min_batches',32)
    if any(type(z.get(k)) is not int or z[k]<0 for k in ('attempted','audited')) or not isinstance(z.get('routes'),list) or len(z['routes'])!=5 or any(type(v) is not int or v<0 for v in z['routes']):raise RuntimeError('LightHead runtime malformed route evidence')
    if qualified_ms({str(m):z},minimum)!=[m]:raise RuntimeError('LightHead runtime insufficient live audit evidence')
    q=entry['qualification']
    from .native_record import validate_native_record
    validate_native_record(q,m)
    if not isinstance(q.get('stock_kernels'),list) or not q['stock_kernels']:raise RuntimeError('LightHead runtime empty stock kernel signature')
    caps=validated_caps(entry['qualification'],m,cfg['capacities'],cfg['seed_count'],cfg['capacity_policy'])
    if not caps or caps!=entry.get('selected_caps'):raise RuntimeError('LightHead runtime cached selected caps invalid')
    enabled=enabled_caps(caps,entry.get("capacity_audit"),z["routes"][0])
    if not enabled or enabled!=entry.get("enabled_caps"):raise RuntimeError("dynamic capacities missing per-capacity evidence")
    return entry

def read_entry(root,key,m,cfg):
    p=cache_path(root,key,m)
    try:entry=json.loads(p.read_text())
    except FileNotFoundError:return None
    except (OSError,ValueError) as e:raise RuntimeError(f'LightHead runtime invalid cache {p}; rerun audit with --refresh-qualification') from e
    return validate(entry,key,m,cfg)

def publish(root,key,m,cfg,q,caps,audit,*,audit_bad,paired_c1_ok,capacity_audit,c1_trace_evidence=None):
    entry=dict(schema=SCHEMA,complete=True,fingerprint=key,m=m,qualification=q,selected_caps=caps,audit=audit,audit_bad=audit_bad,paired_c1_ok=paired_c1_ok)
    if c1_trace_evidence is not None:entry["c1_trace_evidence"]=c1_trace_evidence
    entry["capacity_audit"]=capacity_audit
    entry["enabled_caps"]=enabled_caps(caps,capacity_audit,audit["routes"][0])
    validate(entry,key,m,cfg)
    p=cache_path(root,key,m);atomic_json(p,entry);return str(p)


def revoke(root,key,m):
    # A later live mismatch invalidates prior empirical evidence for this key/M.
    cache_path(root,key,m).unlink(missing_ok=True)
