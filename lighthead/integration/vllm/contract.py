"""Geometry and projection contracts; strict mode also checks model identity."""
CLASSES={'qwen3':('qwen3','Qwen3ForCausalLM'),
         'qwen3_moe':('qwen3_moe','Qwen3MoeForCausalLM'),
         'llama':('llama','LlamaForCausalLM'),
         'qwen3_5':('qwen3_5','Qwen3_5ForConditionalGeneration'),
         'qwen3_5_text':('qwen3_5','Qwen3_5ForCausalLM'),
         'qwen3_5_moe':('qwen3_5','Qwen3_5MoeForConditionalGeneration'),
         'qwen3_5_moe_text':('qwen3_5','Qwen3_5MoeForCausalLM'),
         'qwen4_exp':('qwen4_exp','Qwen4ExpForConditionalGeneration'),
         'qwen4_exp_text':('qwen4_exp','Qwen4ExpForCausalLM'),
         'qwen4_moe':('qwen4_exp','Qwen4ExpForConditionalGeneration'),
         'qwen4_moe_text':('qwen4_exp','Qwen4ExpForCausalLM'),
         'gemma4':('gemma4_mm','Gemma4ForConditionalGeneration'),
         'gemma4_text':('gemma4','Gemma4ForCausalLM')}

WRAPPERS={'qwen3_5':'qwen3_5_text','qwen3_5_moe':'qwen3_5_moe_text','gemma4':'gemma4_text',
          'qwen4_exp':'qwen4_exp_text','qwen4_moe':'qwen4_moe_text'}
QWEN35_TYPES=('qwen3_5','qwen3_5_text','qwen3_5_moe','qwen3_5_moe_text')
GEMMA4_TYPES=('gemma4','gemma4_text')
QWEN4_TYPES=('qwen4_exp','qwen4_exp_text','qwen4_moe','qwen4_moe_text')
# Released Qwen4 configs use a different architecture name from the
# NVIDIA implementation registered in vLLM.
ARCHITECTURES={'qwen4_moe':'Qwen4MoeForConditionalGeneration',
               'qwen4_moe_text':'Qwen4MoeForCausalLM'}
QWEN4_NVIDIA_MODULE='vllm.models.qwen4_exp.nvidia.model'

# vLLM 0.34.0 ships a separate NVIDIA implementation of the dense Qwen3.5
# family. Its CausalLM uses the same ParallelLMHead, LogitsProcessor and
# neutral compute_logits; the wrapper delegates to its language_model.
# Select only this exact reviewed module, and still verify class identity.
QWEN35_NVIDIA_MODULE='vllm.models.qwen3_5.nvidia.model'


def text_config(c, *, performance=False):
    if performance:
        # HF multimodal wrappers need not share a model_type naming scheme.
        for key in ('text_config','language_config','llm_config','language_model_config'):
            t=c.get(key)
            if isinstance(t,dict) and 'vocab_size' in t and 'hidden_size' in t:return t
        return c
    if c.get('model_type') in WRAPPERS:
        t=c.get('text_config')
        if not isinstance(t,dict) or t.get('model_type') not in (None,WRAPPERS[c['model_type']]):
            raise ValueError('unsupported nested text configuration')
        return t
    return c


def validate_config(c, *, require_vocab_alignment=True, performance=False):
    """Validate geometry; family and architecture names are strict-only.

    vLLM can normalize a checkpoint architecture to a different registry name.
    The ordinary performance path qualifies the actual loaded projection.
    """
    if not performance and c.get('model_type') not in CLASSES:raise ValueError('unsupported model type')
    t=text_config(c,performance=performance)
    n,d=int(t['vocab_size']),int(t['hidden_size'])
    hidden_alignment=128 if performance else 256
    if (require_vocab_alignment and n%128) or d%hidden_alignment or n<4096 or d<256:raise ValueError(f'unsupported aligned head geometry: vocab={n}, hidden={d}; requires vocab >=4096 aligned to 128 (ordinary path), hidden >=256 aligned to {hidden_alignment}')
    if not performance and c.get('architectures'):
        expected=[ARCHITECTURES.get(c['model_type'],CLASSES[c['model_type']][1])]
        if c['architectures']!=expected:
            raise ValueError(f'unexpected architecture: actual={c["architectures"]!r}; expected={expected!r}')
    return n,d


def class_name(obj):
    return f'{type(obj).__module__}.{type(obj).__qualname__}'


def model_class_issue(model,hf, *, require_vocab_alignment=True, performance=False):
    """Performance uses loaded head layout and live projection probes, not module names."""
    import importlib
    try:
        validate_config(hf.to_dict(),require_vocab_alignment=require_vocab_alignment,performance=performance)
        if performance:
            head_model(model,hf,performance=True)
            return None
        module,name=CLASSES[hf.model_type]
        module_path='vllm.model_executor.models.'+module
        if hf.model_type in QWEN35_TYPES and type(model).__module__==QWEN35_NVIDIA_MODULE:
            module_path=QWEN35_NVIDIA_MODULE
        if hf.model_type in QWEN4_TYPES:
            module_path=QWEN4_NVIDIA_MODULE
        # Import only the actually selected implementation, avoiding optional
        # NVIDIA dependencies / duplicate registry imports on other backends.
        mod=importlib.import_module(module_path)
        if type(model) is not getattr(mod,name):
            return f'model class={class_name(model)} expected={mod.__name__}.{name}'
        if hf.model_type in WRAPPERS:
            inner_module,inner_name=CLASSES[WRAPPERS[hf.model_type]]
            inner_mod=mod if inner_module==module else importlib.import_module('vllm.model_executor.models.'+inner_module)
            if type(model.language_model) is not getattr(inner_mod,inner_name):
                return f'language_model class={class_name(model.language_model)} expected={getattr(inner_mod,"__name__",inner_module)}.{inner_name}'
    except (AttributeError,ImportError,ValueError,KeyError,TypeError) as e:
        return f'model class/config check: {type(e).__name__}: {e}; actual={class_name(model)}'
    return None


def model_class_ok(model,hf, *, require_vocab_alignment=True):
    return model_class_issue(model,hf,require_vocab_alignment=require_vocab_alignment) is None


def projection_issues(model,hf,lm,lp,*,shape,vocab,tp,model_dtype,allowed_dtypes,quant_methods,require_tied=True,allow_softcap=False,performance=False):
    """Evaluate precisely the existing neutral FP16/BF16 head contract.

    These checks run only at startup. Return actual and expected values for
    every failing requirement so a stock-only diagnostic explains the cause.
    """
    issues=[]
    if hf.model_type in QWEN4_TYPES and tp not in (1,2):
        issues.append('Qwen3.8/Qwen4 acceleration is experimental TP1/TP2 only')
    w=getattr(lm,'weight',None)
    if w is None:issues.append(f'missing LM head weight (lm_head={class_name(lm)})')
    else:
        if w.dtype not in allowed_dtypes:issues.append(f'weight dtype={w.dtype} allowed={allowed_dtypes}')
        if model_dtype!=w.dtype:issues.append(f'model dtype={model_dtype} != weight dtype={w.dtype}')
        if not w.is_contiguous():issues.append(f'noncontiguous weight stride={tuple(w.stride())}')
        if tuple(w.shape)!=tuple(shape):issues.append(f'weight shape={tuple(w.shape)} expected={tuple(shape)}')
        if not performance and require_tied and not tied_storage_ok(model,hf,lm):
            issues.append('tied embedding and LM head do not share identical storage')
    if getattr(lm,'tp_size',tp if performance else None)!=tp:issues.append(f'lm_head.tp_size={getattr(lm,"tp_size",None)} expected={tp}')
    method=getattr(lm,'quant_method',None)
    if not performance and not isinstance(method,quant_methods):issues.append(f'LM head quant_method={class_name(method)} not reviewed unquantized method')
    if getattr(lm,'bias',None) is not None:issues.append('LM head bias present')
    if lp is None:issues.append('missing logits_processor')
    else:
        hd=getattr(lp,'head_dtype',None)
        if hd is not None and (w is None or hd!=w.dtype):issues.append(f'logits_processor.head_dtype={hd} != weight dtype={getattr(w,"dtype",None)}')
        if getattr(lp,'soft_cap',None) is not None:
            # The existing softcap adapter can qualify other positive caps in performance mode.
            import math
            cap=lp.soft_cap;expected=text_config(hf.to_dict(),performance=performance).get('final_logit_softcapping')
            if not (allow_softcap and (performance or (hf.model_type in GEMMA4_TYPES and cap==expected)) and tp in (1,2) and isinstance(cap,(float,int)) and math.isfinite(cap) and cap>0):
                issues.append(f'logits_processor.soft_cap={cap} (requires compatible native-16-bit softcap path)')
        if getattr(lp,'logits_as_input',False):issues.append('logits_processor.logits_as_input=True')
        if float(getattr(lp,'scale',1.))!=1.:issues.append(f'logits_processor.scale={lp.scale}')
        if getattr(lp,'org_vocab_size',vocab if performance else None)!=vocab:issues.append(f'logits_processor.org_vocab_size={getattr(lp,"org_vocab_size",None)} expected={vocab}')
    return issues


def model_state_ok(state,hf, *, performance=False, speculative=False):
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState
    if speculative:
        # The adapter replaces sampling only; keep hybrid KV/cache handling
        # in vLLM. Require the exact inherited projection and one bonus token,
        # not the concrete DefaultModelState class.
        return (isinstance(state,DefaultModelState)
                and type(state).compute_sample_logits is DefaultModelState.compute_sample_logits
                and getattr(state,'num_new_sampled_tokens_per_step',None)==1)
    if type(state) is DefaultModelState:return True
    if performance:
        return (callable(getattr(state,'compute_sample_logits',None))
                and getattr(state,'num_new_sampled_tokens_per_step',None)==1)
    if hf.model_type in QWEN4_TYPES:
        # PLE context and cache management remain entirely in vLLM.
        # Accept only the reviewed state and unchanged projection method.
        try:
            from vllm.models.qwen4_exp.nvidia.model_state import Qwen4ExpModelState
        except ImportError:
            return False
        return (type(state) is Qwen4ExpModelState
                and Qwen4ExpModelState.compute_sample_logits is DefaultModelState.compute_sample_logits
                and state.num_new_sampled_tokens_per_step==1)
    if hf.model_type not in QWEN35_TYPES:return False
    # vLLM 0.34 MambaHybridModelState inherits the exact same projection
    # method. Its cache/postprocess logic is outside GPUModelRunner.sample
    # and stays untouched. Reject an override or unfamiliar state type.
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
    return (type(state) is MambaHybridModelState
            and MambaHybridModelState.compute_sample_logits is DefaultModelState.compute_sample_logits
            and state.num_new_sampled_tokens_per_step==1)


def head_model(model,hf, *, performance=False):
    """Resolve a loaded projection rather than requiring wrapper class names."""
    if not performance:
        return model.language_model if hf.model_type in WRAPPERS else model
    # Prefer the actual wrapper projection if it exposes both objects.
    # The full model-state projection is qualified before acceleration.
    inner=getattr(model,'model',None)
    for candidate in (model,getattr(model,'language_model',None),
                      getattr(inner,'language_model',None),inner):
        if (getattr(candidate,'lm_head',None) is not None
                and getattr(candidate,'logits_processor',None) is not None):
            return candidate
    raise ValueError(f'missing LM head/logits processor in {class_name(model)}')


def tied_storage_ok(model,hf,lm):
    c=hf.to_dict();t=text_config(c)
    if not t.get('tie_word_embeddings',c.get('tie_word_embeddings',True)):return True
    try:
        w=lm.weight;e=model.model.embed_tokens.weight
        return (w.device==e.device and w.dtype==e.dtype and w.shape==e.shape
                and w.stride()==e.stride() and w.data_ptr()==e.data_ptr())
    except (AttributeError,TypeError):return False


def checkpoint_tensor(model,c,name):
    """Resolve real floating head/norm names without accepting quantized tensors."""
    import json
    ix=model/'model.safetensors.index.json'
    keys=json.loads(ix.read_text())['weight_map'] if ix.exists() else None
    if keys is None:
        from safetensors import safe_open
        with safe_open(str(model/'model.safetensors'),framework='pt',device='cpu') as f:
            keys=dict.fromkeys(f.keys(),'model.safetensors')
    candidates=[name]
    if c.get('model_type') in QWEN35_TYPES+GEMMA4_TYPES+QWEN4_TYPES:
        if name in ('model.norm.weight','model.embed_tokens.weight'):
            candidates=['model.language_model.'+name.removeprefix('model.'),'language_model.'+name,'language_model.'+name.removeprefix('model.'),name]
        elif name=='lm_head.weight':
            candidates=[name,'language_model.'+name,'model.language_model.'+name]
    for key in candidates:
        if key in keys:return model/keys[key],key
    prefixes=tuple(key.removesuffix('.weight')+'.' for key in candidates)
    quant_suffixes=('qweight','qzeros','scales','g_idx','weight_packed','weight_scale','weight_zero_point','weight_shape','weight_scale_inv')
    quantized=sorted(key for key in keys if key.startswith(prefixes) and key.rsplit('.',1)[-1] in quant_suffixes)
    if quantized:
        raise ValueError(f'quantized checkpoint tensor {name} is unsupported by LightHead; found {quantized[:8]}; use a floating LM Head/embedding checkpoint')
    raise ValueError(f'missing floating checkpoint tensor {name}; checked {candidates}')


def checkpoint_head_name(c):
    t=text_config(c)
    return 'model.embed_tokens.weight' if t.get('tie_word_embeddings',c.get('tie_word_embeddings',True)) else 'lm_head.weight'


def preflight(model, *, performance=False):
    import json
    from pathlib import Path
    p=Path(model);cfg=json.loads((p/'config.json').read_text(encoding='utf-8'))
    # Snapshot completeness is checked by model_cache. In performance mode
    # vLLM resolves tensor aliases, ties and quantization. Validate the real
    # loaded floating head, not guessed checkpoint tensor names.
    if performance:return cfg
    from safetensors import safe_open
    n,d=validate_config(cfg)
    tensors=[(checkpoint_head_name(cfg),(n,d))]
    # The hyper-connection mixer has branch-specific norms, not model.norm.
    if cfg['model_type'] not in QWEN4_TYPES:
        tensors.append(('model.norm.weight',(d,)))
    for name,shape in tensors:
        file,key=checkpoint_tensor(p,cfg,name)
        with safe_open(str(file),framework='pt',device='cpu') as sf:
            view=sf.get_slice(key)
            if tuple(view.get_shape())!=shape or view.get_dtype() not in ('F16','BF16','F32'):raise ValueError(f'{key}: expected full floating tensor {shape}')
    return cfg


def resolve_evaluation_model(model, *, performance=False):
    """Pin one local snapshot before offline evaluation workers are started."""
    import os
    from lighthead.data.model_cache import resolve_model, enabled
    path = resolve_model(str(model), os.environ.get('MODEL_REVISION', 'main'),
                         local_only=enabled('LIGHTHEAD_HF_LOCAL_ONLY') or enabled('HF_HUB_OFFLINE'),
                         refresh=enabled('LIGHTHEAD_HF_REFRESH'))
    return path, preflight(path,performance=performance)
