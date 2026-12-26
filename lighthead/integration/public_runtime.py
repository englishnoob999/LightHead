"""Opt-in serving startup. No workloads, E2E audit, or performance search.
Native qualification is empirical and separate from research audit evidence.
"""
import hashlib
import atexit
import shutil
import json
import os
import tempfile
from pathlib import Path
from lighthead.sampling.policy import f32
from lighthead.integration.bootstrap import rn_assumptions_accepted
from lighthead.integration.shape_policy import MAX_M,MAX_SEED_UNION,MAX_SPEC_M,MAX_TP_SPEC_M,MAX_SPEC_SEED_UNION,shapes,geometry_ok,execution_mode,padding_enabled

from .defaults import BASE_BITS,REFINEMENTS,DEFAULT_MAX_M,SERVING_MAX_M,SERVING_FAST_DEFAULTS,serving_default_base_bits,serving_query_defaults,apply_measured_serving_defaults,MEASURED_ROUTE_ENV,serving_spec_max_m,serving_preset_snapshot
from .tensor_parallel.strategies import STRATEGY

_registered=False


def options(tp, max_m=None, *, decode_widths=None, default_bits=BASE_BITS, bf16_mtp=False):
    speculative=decode_widths is not None
    configured_max=os.getenv('LIGHTHEAD_MAX_M')
    requested_max=configured_max if max_m is None else max_m
    split_seeds=speculative and tp>1 and requested_max is not None and int(requested_max)>MAX_SPEC_M
    limit=(MAX_TP_SPEC_M if split_seeds else MAX_SPEC_M) if speculative else MAX_M
    if max_m is None:
        max_m_default=limit if speculative else DEFAULT_MAX_M
        m=int(configured_max) if configured_max is not None else max_m_default
    else:
        m=max_m
    s=int(os.getenv('LIGHTHEAD_SEED_COUNT','32'))
    if speculative:
        k,p,t=1,1.,1.
    else:
        k=int(os.getenv('LIGHTHEAD_TOP_K','20'))
        p=f32(float(os.getenv('LIGHTHEAD_TOP_P','0.95')));t=f32(float(os.getenv('LIGHTHEAD_TEMPERATURE','0.6')))
    if tp<1 or not (1<=m<=limit and 1<=k<=s<=256 and 0<p<=1 and 0<t<float('inf')):
        raise ValueError(f'LightHead requires positive TP, MAX_M=1..{limit}, 1<=top_k<=seed_count<=256, valid top_p/temperature')
    if speculative:
        m=min(m,max(width*count for width,count in decode_widths.items()))
        if configured_max is None and max_m is None:
            m=min(m,MAX_SPEC_SEED_UNION//s)
    if not geometry_ok(m,s,speculative=speculative,split_seeds=split_seeds):raise ValueError('LightHead seed geometry exceeds the startup capacity limit')
    policy=execution_mode(os.getenv('LIGHTHEAD_MODE'))
    audit=os.getenv('LIGHTHEAD_DEV_FULL_AUDIT')=='1'
    if audit:policy='strict'
    padding=padding_enabled(policy,tp,speculative=speculative,audit=audit)
    if speculative:
        spec_padding=os.getenv('LIGHTHEAD_SPEC_PAD_M','1')
        if spec_padding not in ('0','1'):raise ValueError('LIGHTHEAD_SPEC_PAD_M must be 0 or 1')
        padding &= spec_padding=='1'
    requested=os.getenv('LIGHTHEAD_BATCH_SIZES')
    selected=shapes(m,[int(v) for v in requested.split(',')] if requested else None,decode_widths=decode_widths,split_seeds=split_seeds,padding=padding)
    cache_dir=os.getenv('LIGHTHEAD_CACHE_DIR')
    if cache_dir is None:
        cache_dir=Path(os.getenv('XDG_CACHE_HOME') or Path.home()/'.cache')/'lighthead'
    cache=Path(cache_dir).expanduser().resolve()
    cache.mkdir(parents=True,exist_ok=True)
    diag=os.getenv('LIGHTHEAD_DEV_DIAGNOSTICS_DIR');root=Path(diag or tempfile.mkdtemp(prefix='runtime-',dir=cache)).resolve();root.mkdir(parents=True,exist_ok=True)
    if not diag:atexit.register(shutil.rmtree,root,ignore_errors=True)
    mode='stock' if diag and os.getenv('LIGHTHEAD_DEV_REFERENCE')=='1' else 'speed'
    cfg=dict(public_startup=True,mode=mode,root=str(root),cache_dir=str(cache/'native_startup'),asset_cache=str(cache/'assets'),batch_sizes=selected,variant='progressive_int5',bound_group=256,ctas=512,warps=4,pipeline='optimized',seed_backend='hierarchical',policy='qualified',seed_count=s,sampler=dict(k=k,p=p,temperature=t),probes=8,assume_native_rn=True,assume_humming_rn=True,capacity_policy='all',dynamic_capacity=True,lt_native=True,lt_workspace_mib=4,lt_full_algos=32,humming_tune=False,humming_native_path=True,conditional_dispatch=True,multimodel_support=True,tuning_plan=None,tuning_plan_sha='humming_default_heuristics',dispatch_plan=None,dispatch_plan_sha=None,linear_backend='runtime',strategy=STRATEGY,adaptive_capacity=True,capacity=1024,wire_capacity=32,profile=False,workspace_mib=4,full_algos=32)

    split_bits=os.getenv('LIGHTHEAD_SPLIT_INT8_HIGH_BITS')
    progressive_bits=int(os.getenv('LIGHTHEAD_PROGRESSIVE_BASE_BITS',str(default_bits)))
    refinements=int(os.getenv('LIGHTHEAD_PROGRESSIVE_REFINEMENTS',str(REFINEMENTS)))
    if split_bits is None and (os.getenv('LIGHTHEAD_SPLIT_INT8_MODE') is not None or os.getenv('LIGHTHEAD_SPLIT_INT8_TILE') is not None):
        raise ValueError('split INT8 mode/tile requires LIGHTHEAD_SPLIT_INT8_HIGH_BITS')
    from lighthead.core.metadata.split_variant import head_variant
    cfg['variant']=head_variant(tp,progressive_bits,int(split_bits) if split_bits is not None else None,
                               os.getenv('LIGHTHEAD_SPLIT_INT8_MODE','split'),int(os.getenv('LIGHTHEAD_SPLIT_INT8_TILE','32')),speculative=speculative,refinements=refinements,bf16_mtp=bf16_mtp)
    cfg["bf16_mtp_target"]=bf16_mtp
    # Diagnostic experiment may isolate ONLY the Native cache, keeping
    # the shared fitted-asset cache intact. Not a serving-mode override.
    native_override=os.getenv('LIGHTHEAD_DEV_NATIVE_CACHE_DIR')
    if diag and native_override:
        cfg['cache_dir']=str(Path(native_override).expanduser().resolve())
    from lighthead.integration.defaults import validate_tp1_rescore
    cfg['tp1_rescore_mode']=validate_tp1_rescore(os.getenv('LIGHTHEAD_TP1_RESCORE_MODE','auto'),
        tp=tp,performance=policy=='performance',speculative=speculative,split_bits=split_bits)
    verify_dynamic=os.getenv('LIGHTHEAD_DEV_VERIFY_DYNAMIC')=='1'
    if verify_dynamic and (not diag or mode!='speed' or tp!=1 or speculative or audit or policy!='performance'):
        raise ValueError('dynamic verification requires ordinary TP1 performance diagnostic speed path')
    cfg['serving_dynamic']=not bool(diag) or verify_dynamic
    cfg['profile']=bool(diag and os.getenv('LIGHTHEAD_DEV_TP_PROFILE')=='1')
    if cfg['profile'] and (speculative or audit):raise ValueError('timed profiling requires ordinary non-audit diagnostic sampling')
    cfg['execution_mode']=policy
    cfg['pad_m']=padding
    for env,key in (('LIGHTHEAD_MIXED_PREFILL','mixed_prefill'),('LIGHTHEAD_SKIP_PADDING_ROWS','skip_padding_rows'),('LIGHTHEAD_TP1_QUERY_RESCUE','tp1_query_rescue'),('LIGHTHEAD_TP1_PRUNE_BOUNDS','tp1_prune_bounds')):
        flag=os.getenv(env,'1')
        if flag not in ('0','1'):raise ValueError(env+' must be 0 or 1')
        # Mixed scheduling and padded-row skipping are shared by ordinary TP1/TP2.
        # The TP2 non-query path can still evaluate all padded rows.
        supported_tp=tp in (1,2) if key in ('mixed_prefill','skip_padding_rows') else tp==1
        cfg[key]=bool(flag=='1' and supported_tp and policy=='performance' and not speculative and not audit)
    cfg['skip_padding_rows'] &= padding
    if policy=='strict' and tp>1 and mode!='stock':
        raise ValueError('strict LightHead acceleration currently requires TP=1; use stock vLLM for strict TP>=2')
    if split_seeds:cfg['split_speculative_seeds']=True
    workspace=os.getenv('LIGHTHEAD_SHARE_WORKSPACE')
    if workspace not in (None,'0','1'):raise ValueError('LIGHTHEAD_SHARE_WORKSPACE must be 0 or 1')
    from lighthead.native.lt_backend.workspace import resolve_workspace,resolve_graph_memory
    cfg['graph_memory']=resolve_graph_memory(os.getenv('LIGHTHEAD_GRAPH_MEMORY'),tp,policy,speculative=speculative)
    cfg['share_workspace']=resolve_workspace({'0':'private','1':'shared',None:None}[workspace],tp)=='shared'
    if os.getenv('LIGHTHEAD_DEV_FULL_AUDIT')=='1':
        if not diag or tp!=1 or mode!='speed':
            raise ValueError('full head audit requires TP1 diagnostic speed path')
        cfg['dev_full_audit']=True
    query_fallback,query_mode=serving_query_defaults(tp,performance=policy=='performance',
        speculative=speculative,diagnostic=bool(diag))
    if query_fallback:
        if tp!=2 or speculative or split_bits is not None:
            raise ValueError('query fallback currently requires TP2 non-speculative three-stage progressive INT5/6/7')
        cfg['tp2_query_fallback']=True
    if query_fallback:cfg['tp2_query_mode']=query_mode
    seed_mode=os.getenv('LIGHTHEAD_TP2_SEED_MODE','native')
    if seed_mode not in ('native','rowwise','rowwise_splitk') or (seed_mode!='native' and not query_fallback):
        raise ValueError('rowwise seed mode requires optimized TP2 query fallback')
    if query_mode=='direct_fused_global' and seed_mode!='native':
        raise ValueError('global threshold requires native seed projection')
    if query_fallback:cfg['tp2_seed_mode']=seed_mode
    query_shadow=os.getenv('LIGHTHEAD_DEV_TP2_QUERY_SHADOW','0')
    if query_shadow not in ('0','1'):raise ValueError('invalid TP2 query shadow flag')
    if query_shadow=='1':
        if not query_fallback or not diag or mode!='speed' or os.getenv('LIGHTHEAD_DEV_TP_PROFILE')=='1':
            raise ValueError('TP2 query shadow requires untimed diagnostic query speed path')
        cfg['tp2_query_shadow']=True
    if tp==2:
        # Match the measured reference full-gather geometry by default. Keep
        # adaptive capacity available as an explicit performance experiment.
        cfg['tp2_capacity_policy']=os.getenv('LIGHTHEAD_TP2_CAPACITY_POLICY','reference')
        cfg['tp2_capacity_override']=int(os.getenv('LIGHTHEAD_TP2_CAPACITY','0'))
        cfg['tp2_assets_override']=os.getenv('LIGHTHEAD_DEV_TP2_ASSETS') if diag else None
        overrides=(0,64,96,128,192,256,384,512,768,1024,1536,2048)
        if speculative:overrides+=(3072,4096)
        if cfg['tp2_capacity_policy'] not in ('reference','adaptive') or cfg['tp2_capacity_override'] not in overrides:
            raise ValueError('invalid TP2 capacity policy or override')
        if cfg['tp2_capacity_override'] and cfg['tp2_capacity_override']<max(k,max(selected)*s):
            raise ValueError('TP2 capacity override must fit the largest seed union')
        cfg['adaptive_capacity']=cfg['tp2_capacity_policy']=='adaptive' and not cfg['tp2_capacity_override']
        cfg['capacity']=cfg['tp2_capacity_override'] or (256 if m==1 and not cfg['adaptive_capacity'] else 1024)
    return cfg


def capacities(m,seed_count,k,tp,*,hint=None,speculative=False):
    # Capacity hints for the qualified capture M; overflow goes to dense fallback.
    from lighthead.native.lt_backend.gate import geometry
    grid=geometry(4096,k,seed_count,m,limit=4096 if speculative or (tp==1 and m>16) else 2048,speculative=speculative)
    if hint is None:hint=(192 if m==1 else 256 if m==2 else 384 if m<=6 else 512 if m<=8 else 1024 if m<=16 else 2048 if m<=32 else 4096) if tp==1 else (256 if m<=2 else 512 if m<=8 else 1024 if m<=16 else 2048)
    seed=next(c for c in grid if c>=m*seed_count)
    final=next(c for c in grid if c>=max(hint,seed,k))
    return sorted({seed,final}),final


def tp2_capacities(m,cfg,*,speculative=False):
    # The reference dynamic benchmark used cap=1024 for every M. C=1
    # also has independent measured evidence for a smaller cap=256.
    # These are reproducible presets, not a claim of optimality on every GPU.
    override=cfg.get('tp2_capacity_override',0)
    policy=cfg.get('tp2_capacity_policy','reference')
    hint=override or ((256 if max(cfg['batch_sizes'])==1 else 1024 if m<=16 else 2048) if policy=='reference' else None)
    return capacities(m,cfg['seed_count'],1 if speculative else cfg['sampler']['k'],2,hint=hint,speculative=speculative)


def cache_key(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def asset_for(w,norm,wh,root):
    """Weight-only rankings from the actual loaded shard; no tokenizer/prompt capture."""
    import torch
    from lighthead.data.channel_layout.prepare import build
    from lighthead.utils.common import sha
    n,d=w.shape;norm=norm.detach().flatten().cpu().contiguous()
    if norm.numel()!=d or not bool(torch.isfinite(norm).all()):raise ValueError('unsupported final norm')
    sources=Path(__file__).resolve().parents[1]
    files=sorted(p for folder in ('data/channel_layout','quantization/base','data/norm_weights') for p in (sources/folder).glob('*.py'))
    key=cache_key(dict(schema=1,weight=wh,norm=hashlib.sha256(norm.view(torch.uint8).numpy().tobytes()).hexdigest(),shape=[n,d],dtype=str(norm.dtype),sources={str(p.relative_to(sources)):sha(p) for p in files},torch=str(torch.__version__)))
    root=Path(root);root.mkdir(parents=True,exist_ok=True);p=root/(key+'.pt')
    meta=dict(n=n,k=d,vocab=n,dtype=str(w.dtype),sha256_fp16=wh)
    if p.is_file():
        try:
            a=torch.load(p,map_location='cpu',weights_only=True)
            if a.get('public_asset_key')==key and a.get('data_free') is True and a.get('meta')==meta:
                print('[LightHead] weight asset cache hit',p,flush=True);return p,a
        except (OSError,ValueError,RuntimeError,KeyError,TypeError):pass
    a=build(w,meta,norm,[],[],128,1024,42);a['public_asset_key']=key
    fd,name=tempfile.mkstemp(dir=root,prefix=key+'.',suffix='.tmp');os.close(fd)
    try:torch.save(a,name);os.replace(name,p)
    finally:Path(name).unlink(missing_ok=True)
    print('[LightHead] weight asset saved',p,flush=True);return p,a


def native_key(key,m,caps):
    return cache_key(dict(schema='startup-native-v2',fingerprint=key,m=m,caps=caps))


def recoverable_native(e):
    # Do not continue after CUDA launch/device errors or OOM.
    return isinstance(e,RuntimeError) and str(e).startswith(('cached Lt','cached full Lt','stock projection mismatch','stock eager/graph mismatch','no full strict Lt descriptor','conditional Lt false branch executed','BF16 stock precision'))


def _native_caps(q,m,caps,seed_count,final,seed_required=None,*,allow_signature_fallback=False):
    from lighthead.native.lt_backend.native_record import validate_native_record
    from lighthead.native.lt_backend.gate import validated_caps
    validate_native_record(q,m,allow_signature_fallback=allow_signature_fallback)
    if not isinstance(q.get('stock_kernels'),list) or not q['stock_kernels']:
        raise RuntimeError('empty Native stock kernel signature')
    z=validated_caps(q,m,caps,seed_count,'all',seed_required=seed_required,allow_signature_fallback=allow_signature_fallback)
    return z if final in z else []


def _native_entry(root,key,m,caps,seed_count,final,seed_required=None,*,allow_signature_fallback=False):
    path=Path(root)/(native_key(key,m,caps)+'.json')
    try:
        entry=json.loads(path.read_text());q=entry['qualification']
        if entry['key']!=native_key(key,m,caps) or entry.get('schema')!='startup-native-v2':raise ValueError('identity')
        native=_native_caps(q,m,caps,seed_count,final,seed_required,allow_signature_fallback=allow_signature_fallback)
        if not native:raise ValueError('ineligible cached shape')
        return path,q,native
    except (OSError,ValueError,KeyError,TypeError,RuntimeError):
        return path,None,[]


def prime_native(root,key,lib,w,shapes,seed_count,probes,budget,algos,*,seed_requirements=None,allow_signature_fallback=False):
    """Batch all cache misses before creating any persistent Head graphs."""
    from .native_qualify_worker import qualify_isolated
    requirements={} if seed_requirements is None else seed_requirements
    missing={m:caps for m,(caps,final) in shapes.items()
             if _native_entry(root,key,m,caps,seed_count,final,requirements.get(m),allow_signature_fallback=allow_signature_fallback)[1] is None}
    if not missing:return {}
    return qualify_isolated(root,lib,w,missing,seed_count,probes,budget,algos,allow_signature_fallback=allow_signature_fallback)


def native_startup(root,key,lib,w,m,caps,seed_count,probes,stock,budget,algos,final,prepared=None,*,scratch=None,seed_required=None,allow_signature_fallback=False,optional_caps=()):
    """Cold and warm paths both restore; profiling is always out of process.

    Cache records are committed only after the actual serving projection and
    imported descriptor pass fresh live checks. Failed shapes remain Stock.
    """
    from lighthead.native.lt_backend.native import restore
    from .native_qualify_worker import qualify_isolated
    from lighthead.integration.graph_runtime.dispatch_cache import atomic_json
    optional=set(optional_caps)
    if final in optional:raise ValueError('final Native capacity cannot be optional')
    restore_options=({'scratch':scratch} if scratch is not None else {})
    if optional:restore_options['optional_caps']=optional
    def restored_caps(backend,qualified):
        # A failed optional live check is excluded from dispatch. Base seed
        # and final descriptors still have their original strict contract.
        return [c for c in qualified if c not in optional or c in backend.plans]
    path,q,native=_native_entry(root,key,m,caps,seed_count,final,seed_required,allow_signature_fallback=allow_signature_fallback)
    if q is not None:
        try:
            b,checks=restore(lib,w,m,native,q,seed_count,probes,stock,budget,algos,verify_stock=True,allow_signature_fallback=allow_signature_fallback,**restore_options)
            return b,q,restored_caps(b,native),True,checks
        except RuntimeError as e:
            if not recoverable_native(e):raise
            print(f'[LightHead] M={m} Native cache requalification: {e}',flush=True);path.unlink(missing_ok=True)
    if prepared is not None and m in prepared:
        q=prepared[m]
    else:
        q=qualify_isolated(root,lib,w,{m:caps},seed_count,probes,budget,algos,allow_signature_fallback=allow_signature_fallback)[m]
    if q is None:return None,None,[],False,[]
    native=_native_caps(q,m,caps,seed_count,final,seed_required,allow_signature_fallback=allow_signature_fallback)
    if not native:return None,q,[],False,[]
    try:
        b,checks=restore(lib,w,m,native,q,seed_count,probes,stock,budget,algos,verify_stock=True,allow_signature_fallback=allow_signature_fallback,**restore_options)
    except RuntimeError as e:
        if not recoverable_native(e):raise
        print(f'[LightHead] M={m} Stock only: isolated Native recheck failed: {e}',flush=True)
        return None,q,[],False,[]
    try:
        atomic_json(path,dict(schema='startup-native-v2',key=native_key(key,m,caps),qualification=q))
        return b,q,restored_caps(b,native),False,checks
    except BaseException:
        b.close();raise


def final_norm(model,hf=None, *, performance=False):
    from lighthead.integration.vllm.contract import QWEN4_TYPES
    if hf is not None and hf.model_type in QWEN4_TYPES:
        # Hyper-connection branches have no single final norm vector.
        # Uniform channel weights are only a data-free layout heuristic;
        # actual LM Head weights and hidden states still define the bounds.
        w=model.lm_head.weight
        return w.new_ones(w.shape[1])
    if performance:
        head=model.lm_head.weight
        w=getattr(getattr(getattr(model,'model',None),'norm',None),'weight',None)
        # Final norm is a layout heuristic only. Unknown/missing/non-vector
        # norms do not affect the actual error bound.
        if w is None or tuple(w.shape)!=(head.shape[1],) or not bool(w.isfinite().all()):
            return head.new_ones(head.shape[1])
    else:w=model.model.norm.weight
    # Qwen3.5 RMSNorm uses a zero-centered learned scale. This is a
    # ranking/diagonal heuristic only; bounds still use actual weights/input.
    if hf is not None and hf.model_type in ('qwen3_5','qwen3_5_text','qwen3_5_moe','qwen3_5_moe_text'):
        return 1.+w.float()
    return w


def eligible_runner(runner, verification=True, *, model_config=None, validate_model=True, require_vocab_alignment=True, performance=False, layout_performance=None):
    """Keep serving settings; the decode guard handles actual eligible steps."""
    from lighthead.integration.vllm.contract import validate_config
    import torch
    model_config = runner.model_config if model_config is None else model_config
    try:
        sc=getattr(runner,'scheduler_config',None) or runner.vllm_config.scheduler_config
        if verification and sc.async_scheduling is not False:return 'verification requires synchronous scheduling',None
        cc=getattr(runner,'cache_config',None) or getattr(getattr(runner,'vllm_config',None),'cache_config',None)
        if verification and getattr(cc,'enable_prefix_caching',None) is not False:return 'verification requires disabled prefix caching',None
        if model_config.dtype not in (torch.float16,torch.bfloat16):return 'FP16/BF16 head required',None
        if model_config.dtype==torch.bfloat16:
            from .runtime_compat import bf16_enabled,bf16_stock_precision_enabled
            if not bf16_enabled(performance=performance):return 'BF16 disabled (strict requires LIGHTHEAD_EXPERIMENTAL_BF16=1)',None
            if (not verification and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                    and (not performance or (os.getenv('LIGHTHEAD_PRESERVE_MATMUL_PRECISION')=='1' and not bf16_stock_precision_enabled()))):return 'BF16 reduced-precision reduction incompatible with RN assumptions',None
        if not verification and getattr(torch.backends.cuda.matmul,'allow_fp16_accumulation',False):return 'FP16 accumulation incompatible with RN assumptions',None
        if validate_model:
            validate_config(model_config.hf_config.to_dict(),require_vocab_alignment=require_vocab_alignment,performance=performance if layout_performance is None else layout_performance)
        m=int(sc.max_num_seqs)
        if m<1:raise ValueError('invalid max_num_seqs')
        return None,m
    except (AttributeError,TypeError,ValueError,KeyError) as e:return str(e),None


# The numerical experiment requires the same deterministic settings in both
# engines. Serving only requires a compatible local projection and sampler.
# The native qualification fingerprints the actual cuBLAS environment and
# rechecks imported descriptors against that projection.
VERIFICATION_ENV={'VLLM_USE_FLASHINFER_SAMPLER':'0',
                  'CUBLAS_WORKSPACE_CONFIG':':4096:8',
                  'VLLM_MARLIN_USE_ATOMIC_ADD':'0'}


def setup_environment(developer):
    if developer:
        for key,value in VERIFICATION_ENV.items():
            if os.getenv(key)!=value:
                raise RuntimeError('LightHead verification requires '+key+'='+value+' before vLLM starts')
    elif execution_mode(os.getenv('LIGHTHEAD_MODE'))=='performance':
        # The native Triton sampler is the tested reference and device
        # recovery implementation. Explicit user settings are respected.
        for key,value in SERVING_FAST_DEFAULTS.items():os.environ.setdefault(key,value)
    # Never change scheduler, graph mode, prefix cache, or request parameters.


def register():
    """Install a lazy hook. TP is discovered from the actual worker, not CLI parsing."""
    global _registered
    if _registered:return
    incompatible=('HS090_CONFIG','HS096_CONFIG','HS098_CONFIG','HS099_CONFIG','HS100_CONFIG','HS101_CONFIG','HS103_CONFIG','HS104_CONFIG','HS120_CONFIG','HS122_CONFIG','HS074_MODE','HS076_CAPTURE','HS088_PREFILL')
    if any(os.getenv(k) for k in incompatible):raise RuntimeError('LightHead cannot be combined with historical Head hooks')
    if not rn_assumptions_accepted():
        raise RuntimeError('LightHead: set USE_LIGHTHEAD=1 to accept the arithmetic assumptions; see README.md')
    developer=bool(os.getenv('LIGHTHEAD_DEV_DIAGNOSTICS_DIR'))
    serving_diag=os.getenv('LIGHTHEAD_SERVING_DIAGNOSTICS_FILE') if not developer else None
    if not developer:
        os.environ.pop('LIGHTHEAD_DIAGNOSTICS_FILE',None)
        if serving_diag:
            target=Path(serving_diag).expanduser().resolve()
            target.parent.mkdir(parents=True,exist_ok=True)
            os.environ['LIGHTHEAD_DIAGNOSTICS_FILE']=str(target)
    if os.getenv('VLLM_BATCH_INVARIANT') not in (None,'0') or os.getenv('VLLM_HUMMING_INPUT_QUANT_CONFIG'):
        from .runtime_compat import reject
        reject('unsupported batch-invariant or input-quant override');return
    draft_defaulted="LIGHTHEAD_SPEC_DRAFT" not in os.environ
    setup_environment(developer)
    import vllm
    from .runtime_compat import version_issue,reject,install_stock_reference,runner_api_issue,prepare_serving_precision
    if developer and os.getenv('LIGHTHEAD_DEV_REFERENCE_ONLY')=='1':
        os.environ['LIGHTHEAD_FORCE_PYTORCH_SAMPLER']='1'
        install_stock_reference();_registered=True;return
    policy=execution_mode(os.getenv('LIGHTHEAD_MODE'))
    reason=version_issue(vllm.__version__,relaxed=policy=='performance' and os.getenv('LIGHTHEAD_DEV_FULL_AUDIT')!='1')
    if reason:
        reject(reason);return
    print(f'[LightHead] vLLM {vllm.__version__}; mode={policy}; checking actual runner ABI',flush=True)
    # Opt-in asynchronous stats snapshots on the actual dynamic graph;
    # never select the fixed benchmark route just to obtain diagnostics.
    os.environ.update(LIGHTHEAD_BASE_MODE='stock',LIGHTHEAD_EXPLICIT_DIAGNOSTICS='0' if serving_diag else '1')
    if developer:os.environ['LIGHTHEAD_FORCE_PYTORCH_SAMPLER']='1'
    try:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
        from vllm.v1.worker.gpu.sample.sampler import Sampler
        reason=runner_api_issue(GPUModelRunner,Sampler)
    except (ImportError,AttributeError) as e:reason=f'vLLM V2 runner unavailable: {e}'
    if reason:
        reject(reason);return
    original=GPUModelRunner.load_model
    import functools
    @functools.wraps(original)
    def lazy(self,*a,**kw):
        from vllm.distributed import get_tensor_model_parallel_world_size,get_pp_group
        tp=get_tensor_model_parallel_world_size()
        spec = getattr(self, 'speculative_config', None)
        policy=execution_mode(os.getenv('LIGHTHEAD_MODE'))
        os.environ['LIGHTHEAD_MODE']=policy
        compatible=policy=='performance' and os.getenv('LIGHTHEAD_DEV_FULL_AUDIT')!='1'
        relaxed=compatible and spec is None
        reason=version_issue(vllm.__version__,relaxed=compatible)
        if reason:
            reject(reason);return original(self,*a,**kw)
        if policy=='strict' and (tp>1 or spec is not None) and not developer:
            print('[LightHead] Stock only: strict mode currently supports ordinary TP1 sampling',flush=True);return original(self,*a,**kw)
        if (tp<1 or get_pp_group().world_size!=1
                or (tp>2 and (spec is None or developer))):
            reject('unsupported TP/PP');return original(self,*a,**kw)
        auto_flags=()
        model_type=getattr(getattr(self.model_config,'hf_config',None),'model_type',None)
        spec_method=getattr(spec,'method','') if spec is not None else None
        if compatible and not developer:
            auto_flags=apply_measured_serving_defaults(model_type,self.model_config.dtype,tp,spec_method=spec_method,draft_defaulted=draft_defaulted)
        from .vllm.speculative import bf16_mtp_target_enabled
        bf16_mtp=bf16_mtp_target_enabled(spec,self.model_config.dtype,tp=tp,performance=compatible and not developer)
        reason,c=eligible_runner(self,verification=developer,
                                 require_vocab_alignment=not (tp>1 and spec is not None and not developer),
                                 performance=relaxed or bf16_mtp,layout_performance=compatible)
        if tp>1:
            import torch,torch.distributed as dist
            query,_=serving_query_defaults(tp,performance=relaxed,speculative=spec is not None,diagnostic=developer)
            if getattr(getattr(self,'model_config',None),'dtype',None)==torch.bfloat16 and not (bf16_mtp or (tp==2 and spec is None and query)):
                reason=reason or 'BF16 sharded head requires ordinary TP2 query fallback or experimental native MTP target'
            from vllm.distributed import get_tp_group
            if spec is None and dist.get_world_size()!=2:
                reject('TP2 needs two world ranks');return original(self,*a,**kw)
            flag=torch.tensor([int(reason is None)],device=self.device,dtype=torch.int32)
            dist.all_reduce(flag,group=get_tp_group().device_group)
            if int(flag.item())!=tp:reason=reason or 'peer runner unsupported'
        if not developer and spec is not None:
            if tp == 1 and reason:
                from .vllm.speculative import draft_enabled
                if draft_enabled(spec):
                    draft_reason, draft_limit = eligible_runner(
                        self, verification=False, model_config=spec.draft_model_config,
                        validate_model=spec.method == 'draft_model',layout_performance=compatible,
                    )
                    if draft_reason is None:
                        reason, c = None, draft_limit
        if reason:
            reject(reason);return original(self,*a,**kw)
        if spec is not None and not developer:
            width=1+spec.num_speculative_tokens
            query_lens=getattr(getattr(self,'vllm_config',None),'get_decode_cudagraph_query_lens',None)
            widths=query_lens(width) if query_lens is not None else {width:c}
            # A speculative engine can still schedule ordinary sampling rows.
            spec_options={"default_bits":7,"bf16_mtp":True} if bf16_mtp else {}
            # Ordinary serving already defaults to a 32-request capacity.
            # Match the final speculative matrix's 32 * verification width
            # when the user has not explicitly provided a LightHead cap.
            if compatible and str(model_type).startswith(('qwen3','qwen4')) and os.getenv('LIGHTHEAD_MAX_M') is None:
                spec_options['max_m']=serving_spec_max_m(width,c,int(os.getenv('LIGHTHEAD_SEED_COUNT','32')),
                    max_rows=MAX_SPEC_M,seed_union=MAX_SPEC_SEED_UNION)
            cfg=options(tp,decode_widths={**widths,1:c},**spec_options)
        else:
            max_env=os.getenv('LIGHTHEAD_MAX_M')
            default_max=SERVING_MAX_M if not developer and compatible else DEFAULT_MAX_M
            # Explicit shapes/seed counts remain supported; an implicit cap
            # must fit the existing total seed-union budget.
            maximum=int(max_env) if max_env is not None else min(default_max,MAX_SEED_UNION//max(1,int(os.getenv('LIGHTHEAD_SEED_COUNT','32'))))
            if not 1<=maximum<=MAX_M:raise ValueError(f'LIGHTHEAD_MAX_M must be 1..{MAX_M}')
            bits=serving_default_base_bits(model_type,self.model_config.dtype) if not developer and compatible else BASE_BITS
            cfg=options(tp,min(c,maximum),**({'default_bits':bits} if bits!=BASE_BITS else {}))
        # Both original live installers own their runner hook thereafter. No file
        # based runtime config, benchmark process, or worker extension required.
        cfg['speculative_runtime']=spec is not None
        if not developer and (relaxed or bf16_mtp):
            import torch
            prepare_serving_precision(torch,self.model_config.dtype,performance=True)
            from lighthead.native.lt_backend.bf16_stock_precision import requested as stock_precision_requested
            if stock_precision_requested(torch,self.model_config.dtype):
                cfg['bf16_stock_precision']=True
                # An independently qualified actual-M projection is required
                # in this initial experiment; no unqualified padded buckets.
                cfg['pad_m']=False
                print('[LightHead] BF16 stock precision preserved; strict Native qualification; exact M only',flush=True)
        # If Stock itself has reduced-precision permission disabled, the
        # strict reference already applies and the optional Lt experiment's
        # stock-precision descriptor contract is unnecessary. Do not raise
        # merely because the auto-selected option cannot be used.
        lt_key=MEASURED_ROUTE_ENV['--tp2-explicit-dense-lt']
        if lt_key in auto_flags and not cfg.get('bf16_stock_precision'):
            os.environ[lt_key]='0'
            auto_flags=tuple(k for k in auto_flags if k!=lt_key)
            print('[LightHead] automatic explicit dense Lt unavailable: Stock precision contract inactive',flush=True)
        if auto_flags:
            cfg['serving_auto_flags']=list(auto_flags)
            print(f'[LightHead] final serving defaults: {", ".join(auto_flags)}',flush=True)
        print(f'[LightHead] variant={cfg["variant"]}; TP={tp}; M={cfg["batch_sizes"]}; query={cfg.get("tp2_query_mode","off")}',flush=True)
        if compatible and not developer:
            rank=0
            if tp>1:
                from vllm.distributed import get_tensor_model_parallel_rank
                rank=get_tensor_model_parallel_rank()
            preset=serving_preset_snapshot(cfg,tp,spec_method=spec_method)
            print(f'[LightHead] serving preset rank={rank} '+json.dumps(preset,sort_keys=True,separators=(',',':')),flush=True)
        GPUModelRunner.load_model=original
        if tp==1:
            from .bootstrap.plugin import install as base_install
            from .vllm.live import install
            if os.getenv('LIGHTHEAD_DEV_DIAGNOSTICS_DIR'):os.environ['LIGHTHEAD_DIAGNOSTICS_FILE']=str(Path(cfg['root'])/'runtime_diagnostics.json')
            base_install();install(cfg)
        else:
            from .tensor_parallel.live import install
            install(cfg)
        return GPUModelRunner.load_model(self,*a,**kw)
    GPUModelRunner.load_model=lazy;_registered=True

