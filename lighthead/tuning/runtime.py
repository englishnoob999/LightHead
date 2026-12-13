"""Bind measured Humming tuning configs to the existing layer only.
No alternate quantization/backend, no runtime tuning, no changes to certificates.
"""
import hashlib,inspect,json,os
from pathlib import Path
from .search import canonical,admissible
from .interval_audit import CONTRACT

SCHEMA=1

def plan_digest(path):
    from lighthead.utils.common import sha
    return sha(path) if path is not None else "humming_default_heuristics"

COMPUTE={'use_f16_accum':False,'gemm_type':'dense'}

def meta(layer):
    c=getattr(layer,'humming_config',None)
    if c is None:c=getattr(layer,'humming_metas',{}).get('')
    if c is None:raise RuntimeError('Humming transformed layer config unavailable')
    if not hasattr(c,'to_str'):raise RuntimeError('unsupported Humming config serialization')
    if c.a_dtype.num_bits!=16 or c.b_dtype.num_bits not in range(3,8) or str(layer.torch_dtype)!='torch.float16':raise RuntimeError('only W3–W7 with FP16 activations supported')
    if getattr(c,'num_experts',0) or getattr(c,'has_bias',False):raise RuntimeError('dense unbiased head only')
    return c

def heuristic(layer,m):
    from humming.tune import get_heuristics_config
    c=meta(layer);sig=inspect.signature(get_heuristics_config)
    kwargs=dict(layer_config=c,use_f16_accum=False)
    if 'device' in sig.parameters:kwargs['device']=layer.weight.device
    if 'shape_m' in sig.parameters:kwargs['shape_m']=m
    z=get_heuristics_config(**kwargs)
    if isinstance(z,str):z=json.loads(z)
    if isinstance(z,list):
        matches=[q[2] for q in z if isinstance(q,(list,tuple)) and len(q)==3 and q[0]<=m<q[1]]
        if len(matches)!=1:raise RuntimeError(f'cannot resolve heuristic M={m}: {z}')
        z=matches[0]
    if not isinstance(z,dict):raise RuntimeError('Humming heuristic API incompatible')
    return json.loads(canonical(z))

def identity(head,asset_sha,variant):
    import torch,humming,subprocess
    from lighthead.utils.common import sha
    l=head.layers[0];c=meta(l);h=hashlib.sha256();p=next(l.parameters())
    # Hash raw packed parameter bytes, not FP16-converted integers. Include permutation.
    for name,t in sorted(list(l.named_parameters())+[('hs_perm',head.perm)]):
        h.update(canonical([name,list(t.shape),str(t.dtype)]).encode())
        for z in t.detach().contiguous().view(torch.uint8).flatten().split(16*1024*1024):h.update(z.cpu().numpy().tobytes())
    root=Path(humming.__file__).resolve().parent
    sources={str(f.relative_to(root)):sha(f) for f in sorted(root.rglob('*')) if f.is_file() and f.suffix in ('.py','.so','.ptx','.cubin','.cu','.cuh','.h','.hpp','.cpp')}
    props=torch.cuda.get_device_properties(p.device)
    driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True,timeout=10).strip().splitlines()[0]
    env={k:v for k,v in os.environ.items() if k.startswith('HUMMING_')}
    return dict(n=head.n,d=head.d,asset_sha=asset_sha,variant=variant,payload_sha=h.hexdigest(),layer_config=c.to_str(),humming_sha=hashlib.sha256(canonical(sources).encode()).hexdigest(),torch=str(torch.__version__),torch_git=str(torch.version.git_version),cuda=torch.version.cuda,driver=driver,gpu=props.name,sm=list(torch.cuda.get_device_capability(p.device)),sms=props.multi_processor_count,humming_env=env)

def check_config(layer,m,c):
    if c is None:return
    base=heuristic(layer,m);lc=meta(layer)
    if not admissible(c,lc.shape_n,lc.shape_k):raise RuntimeError('unsafe tuning geometry')
    allowed={'block_shape','warp_shape','num_stages','num_ctas_per_sm','use_stream_k','evict_weights_first'}
    if any(c.get(k)!=base.get(k) for k in set(c)|set(base) if k not in allowed):raise RuntimeError('unexpected tuning field changed')

def invoke(layer,x,config):
    if config is None:return layer(x)
    # The installed API owns kernel construction. Never route through Triton GEMM.
    return layer(x,compute_config=COMPUTE,tuning_config=config)

def bind(head,plan):
    if not plan: return lambda: None
    l=head.layers[0];original=l.forward
    if getattr(l,'_lighthead_tuned',False):raise RuntimeError('layer already tuned')
    sig=inspect.signature(original)
    if not {'compute_config','tuning_config'}<=set(sig.parameters):raise RuntimeError('Humming forward API incompatible')
    for m,c in plan.items():check_config(l,int(m),c)
    def forward(x,*args,**kwargs):
        if args or kwargs:raise RuntimeError('unexpected tuned head call contract')
        cfg=plan.get(str(x.shape[0]))
        if cfg is None:return original(x)
        return original(x,compute_config=COMPUTE,tuning_config=cfg)
    l.forward=forward;l._lighthead_tuned=True
    def undo():l.forward=original;l._lighthead_tuned=False
    return undo

def load_plan(path,head,asset_sha,variant,ms):
    if path is None:
        return {}
    z=json.loads(Path(path).read_text())
    if z.get('contract')!=CONTRACT or z.get('schema')!=SCHEMA or z.get('complete') is not True or z.get('source')!='captured_rows_regrouped':raise RuntimeError('complete real-capture tuning plan required')
    if identity(head,asset_sha,variant)!=z.get('identity'):raise RuntimeError('tuning identity mismatch; retune in this environment')
    out={}
    for m in ms:
        q=z['shapes'][str(m)]
        if q.get('holdout_bad')!=0 or q.get('holdout_batches',0)<1 or q.get('initial_holdout_bad')!=0 or q.get('forced_fallback_ok') is not True:raise RuntimeError('missing independent validation')
        out[str(m)]=q['config'];check_config(head.layers[0],m,q['config'])
    return out

def startup_check(head,plans):
    import torch
    from lighthead.native.lt_backend.native import capture
    from .interval_audit import InitialAudit,clean
    import torch.nn.functional as F
    l=head.layers[0];dev=head.w.device
    rng=torch.Generator(device=dev).manual_seed(132901)
    for key,c in plans.items():
        if c is None:continue
        m=int(key);check_config(l,m,c)
        x=torch.zeros((m,head.d),device=dev,dtype=torch.float16)
        hp=x.index_select(1,head.perm).contiguous()
        g,y=capture(lambda:invoke(l,hp,c),dev)
        for scale in (.125,1.,.001):
            x.copy_(torch.randn(x.shape,device=dev,dtype=x.dtype,generator=rng)*scale)
            hp.copy_(x.index_select(1,head.perm));ref=F.linear(x,head.w)
            audit=InitialAudit(head,x,ref);eager=invoke(l,hp,c);g.replay()
            for output in (eager,y):
                r=audit.check(output)
                if not clean(r):raise RuntimeError(f'fresh tuned initial interval mismatch M={m}: {r}; retune')
        del g,y
