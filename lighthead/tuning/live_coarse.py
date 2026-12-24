"""Opt-in startup-only tuning of the existing W5A16 Humming projection.

Same payload, same FP32 accumulation contract, same interval metadata. The
ordinary graph's existing checks still run after tuning. Synthetic probes
are fresh qualification, not a replacement for real same-state validation.
Never tune during replay or change the Native Lt qualification cache.
"""
import json
import math
import os
import statistics
from pathlib import Path
from . import runtime
from .search import candidates
from lighthead.integration.graph_runtime.dispatch_cache import atomic_json
from lighthead.native.lt_backend.cache import key_digest

SCHEMA=1
MIN_GAIN=.02


def enabled(env=None):
    env=os.environ if env is None else env
    return env.get('LIGHTHEAD_COARSE_TUNE')=='1'


def settings(env=None):
    env=os.environ if env is None else env
    opts=dict(min_m=int(env.get('LIGHTHEAD_COARSE_TUNE_MIN_M','16')),
              max_candidates=int(env.get('LIGHTHEAD_COARSE_TUNE_MAX_CANDIDATES','24')),
              iters=int(env.get('LIGHTHEAD_COARSE_TUNE_ITERS','8')))
    if min(opts.values())<1:raise ValueError('coarse tuning settings must be positive')
    return opts


def gain(base,tuned):
    if not all(math.isfinite(x) and x>0 for x in (base,tuned)):
        raise ValueError('invalid coarse timing')
    return 1-tuned/base


def faster_pair(base,tuned,ratio,min_gain=MIN_GAIN):
    """Require a repeatable paired improvement, never a slower median."""
    return gain(base,tuned)>0 and math.isfinite(ratio) and 0<ratio<=1-min_gain


def cache_file(root,identity,m,opts):
    key=dict(schema=SCHEMA,identity=identity,options=opts)
    return Path(root)/key_digest(key)/f'm{m}.json'


def read_result(path):
    try:
        r=json.loads(path.read_text())
        if (r['schema']!=SCHEMA or not isinstance(r['config'],(dict,type(None)))
                or type(r['measured']) is not int or r['measured']<0
                or gain(r['baseline_us'],r['selected_us'])<0
                or (r['config'] is None and r['baseline_us']!=r['selected_us'])):
            return None
        return r
    except (OSError,ValueError,TypeError,KeyError):return None


def payload_bytes(layer):
    return sum(t.numel()*t.element_size() for t in (layer.weight,layer.weight_scale))


def _config_error(exc):
    # Only pre-launch validation/compile failures are recoverable. Never
    # swallow CUDA faults (including failed graph capture) and keep tuning.
    fatal=('cuda error','illegal memory','launch failure','capture','device-side',
           'out of memory','misaligned address','unspecified launch')
    return isinstance(exc,(AssertionError,ValueError,TypeError)) and not any(
        token in str(exc).lower() for token in fatal)


def _paired(torch,baseline,other,device,iters,rounds=3):
    def elapsed(g):
        e0=torch.cuda.Event(enable_timing=True);e1=torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):g.replay()
        e1.record();e1.synchronize()
        return e0.elapsed_time(e1)*1000/iters
    bs=[];cs=[];ratios=[]
    for i in range(rounds):
        if i%2:a,b=elapsed(baseline),elapsed(other)
        else:b,a=elapsed(other),elapsed(baseline)
        gain(a,b);bs.append(a);cs.append(b);ratios.append(b/a)
    # Use paired relative measurements to cancel slow clock drift.
    return statistics.median(bs),statistics.median(cs),statistics.median(ratios)


def tune_shape(head,m,opts):
    import torch
    from lighthead.native.lt_backend.native import capture
    layer=head.layers[0];dev=head.w.device
    lc=runtime.meta(layer)
    try:
        base=runtime.heuristic(layer,m)
        configs=candidates(base,m,lc.shape_n,lc.shape_k,opts['max_candidates'])
    except (RuntimeError,ValueError,TypeError,AttributeError) as exc:
        # The heuristic/config generator has not launched GPU work.
        print(f'[LightHead] coarse tuning M={m} unsupported heuristic: {exc}',flush=True)
        return None
    rng=torch.Generator(device=dev).manual_seed(109192+m)
    x=torch.randn((m,head.d),device=dev,dtype=head.w.dtype,generator=rng)*.125
    hp=head.coarse_input(x)
    # Keep a single baseline graph plus one candidate graph. The full
    # vocabulary projection already exists; no alternate weights are loaded.
    bg,by=capture(lambda:runtime.invoke(layer,hp,None),dev)
    bg.replay();torch.cuda.synchronize(dev)
    if not bool(torch.isfinite(by).all().item()):
        raise RuntimeError('nonfinite default Humming output')
    baseline,_,_=_paired(torch,bg,bg,dev,opts['iters'])
    ranked=[];rejected=[]
    for index,cfg in enumerate(configs):
        try:
            runtime.check_config(layer,m,cfg)
            y=runtime.invoke(layer,hp,cfg);torch.cuda.synchronize(dev)
            if y.shape!=by.shape or y.dtype!=by.dtype:
                raise ValueError('unexpected Humming output contract')
            del y
        except Exception as exc:
            if not _config_error(exc):raise
            rejected.append(dict(index=index,reason=str(exc)[:200]));continue
        # A capture/runtime CUDA error is not a recoverable config rejection.
        g,y=capture(lambda:runtime.invoke(layer,hp,cfg),dev)
        g.replay();torch.cuda.synchronize(dev)
        if bool(torch.isfinite(y).all().item()):
            a,b,ratio=_paired(torch,bg,g,dev,opts['iters'])
            ranked.append((ratio,index,cfg,a,b))
        else:rejected.append(dict(index=index,reason='nonfinite coarse output'))
        del g,y
    # Re-measure the best candidates against the baseline, then fresh-check
    # the initial outward intervals against Stock on independent probes.
    winner=None;selected_us=baseline;ratios=[]
    for _,index,cfg,_,_ in sorted(ranked,key=lambda item:item[0])[:3]:
        g,y=capture(lambda:runtime.invoke(layer,hp,cfg),dev)
        a,b,ratio=_paired(torch,bg,g,dev,opts['iters'])
        del g,y
        if faster_pair(a,b,ratio):
            ratios.append((ratio,index,cfg,a,b))
    del bg,by,hp,x
    torch.cuda.synchronize(dev)
    for ratio,index,cfg,a,b in sorted(ratios,key=lambda item:item[0]):
        try:runtime.startup_check(head,{str(m):cfg})
        except RuntimeError as exc:
            if not str(exc).startswith('fresh tuned initial interval mismatch'):raise
            rejected.append(dict(index=index,reason=str(exc)[:200]));continue
        winner=cfg;baseline=a;selected_us=b;break
    return dict(schema=SCHEMA,config=winner,baseline_us=baseline,selected_us=selected_us,
                candidates=len(configs),measured=len(ranked),rejected=rejected)


def tune(head,ms,key,root,opts=None):
    """Return active per-M config map and JSON-safe measurement records."""
    import torch
    opts=settings() if opts is None else opts
    layer=head.layers[0]
    # Existing runtime binder/metadata contract restricts explicit tuning
    # to FP16 W3-W7. This experiment specifically targets W5A16.
    try:
        lc=runtime.meta(layer)
        if lc.b_dtype.num_bits!=5:
            print('[LightHead] coarse tuning requires W5A16',flush=True);return {},{}
        import inspect
        if not {'compute_config','tuning_config'}<=set(inspect.signature(layer.forward).parameters):
            print('[LightHead] coarse tuning unavailable: Humming forward API',flush=True);return {},{}
    except (RuntimeError,TypeError,ValueError,AttributeError) as exc:
        print(f'[LightHead] coarse tuning unavailable: {exc}',flush=True);return {},{}
    identity=dict(runtime=key,humming_config=lc.to_str(),
                  env={k:v for k,v in os.environ.items() if k.startswith('HUMMING_')})
    plans={};records={};nbytes=payload_bytes(layer)
    for m in sorted(set(ms)):
        if m<opts['min_m']:continue
        file=cache_file(root,identity,m,opts)
        cached=read_result(file);hit=False
        if cached is not None:
            try:
                runtime.check_config(layer,m,cached['config'])
                if cached['config'] is not None:
                    runtime.startup_check(head,{str(m):cached['config']})
                hit=True
            except (ValueError,AssertionError,TypeError) as exc:
                if not _config_error(exc):raise
            except RuntimeError as exc:
                if not str(exc).startswith(('fresh tuned initial interval mismatch','unsafe tuning geometry','unexpected tuning field changed')):raise
        if hit:r=cached
        else:
            print(f'[LightHead] coarse tuning M={m} start',flush=True)
            r=tune_shape(head,m,opts)
            if r is None:continue
            atomic_json(file,r)
        r=dict(r,cache_hit=hit,payload_bytes=nbytes,
               payload_gbs=nbytes/(r['selected_us']*1000))
        records[str(m)]=r
        if r['config'] is not None:plans[str(m)]=r['config']
        print(f"[LightHead] coarse tuning M={m} baseline_us={r['baseline_us']:.1f} "
              f"selected_us={r['selected_us']:.1f} gain={gain(r['baseline_us'],r['selected_us']):.2%} "
              f"packed_bytes={nbytes} payload_GBps={r['payload_gbs']:.1f} "
              f"config={'tuned' if r['config'] is not None else 'default'} measured={r['measured']} "
              f"cache_hit={hit}",flush=True)
        torch.cuda.synchronize(head.w.device);torch.cuda.empty_cache()
    return plans,records


def revoke_shape(root,key,head,m,opts=None):
    # Used only if the actual serving graph rejected a tuned configuration.
    opts=settings() if opts is None else opts
    lc=runtime.meta(head.layers[0])
    identity=dict(runtime=key,humming_config=lc.to_str(),
                  env={k:v for k,v in os.environ.items() if k.startswith('HUMMING_')})
    cache_file(root,identity,m,opts).unlink(missing_ok=True)
