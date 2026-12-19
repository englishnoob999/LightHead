"""Fail closed; explicitly reviewed neutral projection model families."""
CLASSES={'qwen3':('qwen3','Qwen3ForCausalLM'),
         'qwen3_moe':('qwen3_moe','Qwen3MoeForCausalLM'),
         'llama':('llama','LlamaForCausalLM'),
         'qwen3_5':('qwen3_5','Qwen3_5ForConditionalGeneration'),
         'qwen3_5_text':('qwen3_5','Qwen3_5ForCausalLM')}


def text_config(c):
    if c.get('model_type')=='qwen3_5':
        t=c.get('text_config')
        if not isinstance(t,dict) or t.get('model_type') not in (None,'qwen3_5_text'):
            raise ValueError('unsupported Qwen3.5 text configuration')
        return t
    return c


def validate_config(c, *, require_vocab_alignment=True):
    if c.get('model_type') not in CLASSES:raise ValueError('unsupported model type')
    t=text_config(c)
    n,d=int(t['vocab_size']),int(t['hidden_size'])
    if (require_vocab_alignment and n%128) or d%256 or n<4096 or d<256:raise ValueError('unsupported aligned head geometry')
    if c.get('architectures') and c['architectures']!=[CLASSES[c['model_type']][1]]:raise ValueError('unexpected architecture')
    return n,d


def model_class_ok(model,hf, *, require_vocab_alignment=True):
    import importlib
    try:
        validate_config(hf.to_dict(),require_vocab_alignment=require_vocab_alignment);module,name=CLASSES[hf.model_type]
        mod=importlib.import_module('vllm.model_executor.models.'+module)
        if type(model) is not getattr(mod,name):return False
        if hf.model_type=='qwen3_5':
            return type(model.language_model) is mod.Qwen3_5ForCausalLM
    except (AttributeError,ImportError,ValueError,KeyError,TypeError):return False
    return True


def model_state_ok(state,hf):
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState
    if type(state) is DefaultModelState:return True
    if hf.model_type not in ('qwen3_5','qwen3_5_text'):return False
    # vLLM 0.34 MambaHybridModelState inherits the exact same projection
    # method. Its cache/postprocess logic is outside GPUModelRunner.sample
    # and stays untouched. Reject an override or unfamiliar state type.
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
    return (type(state) is MambaHybridModelState
            and MambaHybridModelState.compute_sample_logits is DefaultModelState.compute_sample_logits
            and state.num_new_sampled_tokens_per_step==1)


def head_model(model,hf):
    """Only call after checking the outer and inner exact model classes."""
    return model.language_model if hf.model_type=='qwen3_5' else model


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
    if c.get('model_type') in ('qwen3_5','qwen3_5_text'):
        if name in ('model.norm.weight','model.embed_tokens.weight'):
            candidates=['model.language_model.'+name.removeprefix('model.'),'language_model.'+name,name]
        elif name=='lm_head.weight':
            candidates=[name,'language_model.'+name,'model.language_model.'+name]
    for key in candidates:
        if key in keys:return model/keys[key],key
    raise ValueError(f'missing floating checkpoint tensor {name}; checked {candidates}')


def checkpoint_head_name(c):
    t=text_config(c)
    return 'model.embed_tokens.weight' if t.get('tie_word_embeddings',c.get('tie_word_embeddings',True)) else 'lm_head.weight'


def preflight(model):
    import json
    from pathlib import Path
    from safetensors import safe_open
    p=Path(model);cfg=json.loads((p/'config.json').read_text());n,d=validate_config(cfg)
    for name,shape in [(checkpoint_head_name(cfg),(n,d)),('model.norm.weight',(d,))]:
        file,key=checkpoint_tensor(p,cfg,name)
        with safe_open(str(file),framework='pt',device='cpu') as sf:
            view=sf.get_slice(key)
            if tuple(view.get_shape())!=shape or view.get_dtype() not in ('F16','BF16','F32'):raise ValueError(f'{key}: expected full floating tensor {shape}')
    return cfg


def resolve_evaluation_model(model):
    """Pin one local snapshot before offline evaluation workers are started."""
    import os
    from lighthead.data.model_cache import resolve_model, enabled
    path = resolve_model(str(model), os.environ.get('MODEL_REVISION', 'main'),
                         local_only=enabled('LIGHTHEAD_HF_LOCAL_ONLY') or enabled('HF_HUB_OFFLINE'),
                         refresh=enabled('LIGHTHEAD_HF_REFRESH'))
    return path, preflight(path)
