"""Fail closed; only explicitly reviewed neutral model families."""
CLASSES={'qwen3':('qwen3','Qwen3ForCausalLM'),'qwen3_moe':('qwen3_moe','Qwen3MoeForCausalLM'),'llama':('llama','LlamaForCausalLM')}

def validate_config(c, *, require_vocab_alignment=True):
    if c.get('model_type') not in CLASSES:raise ValueError('unsupported model type')
    n,d=int(c['vocab_size']),int(c['hidden_size'])
    if (require_vocab_alignment and n%128) or d%256 or n<4096 or d<256:raise ValueError('unsupported aligned head geometry')
    if c.get('architectures') and c['architectures']!=[CLASSES[c['model_type']][1]]:raise ValueError('unexpected architecture')
    return n,d

def model_class_ok(model,hf, *, require_vocab_alignment=True):
    import importlib
    try:
        validate_config(hf.to_dict(),require_vocab_alignment=require_vocab_alignment);module,name=CLASSES[hf.model_type]
        cls=getattr(importlib.import_module('vllm.model_executor.models.'+module),name)
    except (AttributeError,ImportError,ValueError,KeyError,TypeError):return False
    return type(model) is cls

def tied_storage_ok(model,hf,lm):
    if not getattr(hf,'tie_word_embeddings',True):return True
    try:
        w=lm.weight;e=model.model.embed_tokens.weight
        return (w.device==e.device and w.dtype==e.dtype and w.shape==e.shape
                and w.stride()==e.stride() and w.data_ptr()==e.data_ptr())
    except (AttributeError,TypeError):return False


def preflight(model):
    import json
    from pathlib import Path
    from safetensors import safe_open
    p=Path(model);cfg=json.loads((p/'config.json').read_text());n,d=validate_config(cfg)
    ix=p/'model.safetensors.index.json'
    keys=json.loads(ix.read_text())['weight_map'] if ix.exists() else None
    head_key='model.embed_tokens.weight' if cfg.get('tie_word_embeddings',True) else 'lm_head.weight'
    for key,shape in [(head_key,(n,d)),('model.norm.weight',(d,))]:
        f=p/(keys[key] if keys is not None else 'model.safetensors')
        with safe_open(str(f),framework='pt',device='cpu') as sf:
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
