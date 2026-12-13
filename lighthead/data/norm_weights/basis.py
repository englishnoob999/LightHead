import argparse, json, math

def names(s):
    return [] if s.lower()=='none' else s.split(',')



def ints(s):
    return [] if s.lower()=='none' else list(map(int,s.split(',')))



def floats(s):
    return [] if s.lower()=='none' else list(map(float,s.split(',')))



def key(spec):return f'int{spec[0]}_g{spec[1]}'



def load_tensor(model,name,device='cpu'):
    from safetensors import safe_open
    cfg=json.loads((model/'config.json').read_text())
    is_qwen35=cfg.get('model_type') in ('qwen3_5','qwen3_5_text')
    # Callers use the canonical final Norm name. Return the *effective* scale,
    # never the zero-centered checkpoint parameter, for Qwen3.5.
    norm35=is_qwen35 and name=='model.norm.weight'
    if is_qwen35 and cfg.get('model_type')=='qwen3_5' and name in ('model.norm.weight','model.embed_tokens.weight'):
        name='model.language_model.'+name.removeprefix('model.')
    index=model/'model.safetensors.index.json'
    f=json.loads(index.read_text())['weight_map'][name] if index.exists() else 'model.safetensors'
    with safe_open(str(model/f),framework='pt',device='cpu') as sf:
        z=sf.get_tensor(name)
    # The serving experiment explicitly uses FP16 checkpoint conversion.
    return (1.0+z.half().float() if norm35 else z).to(device)



def scale_vector(v,alpha,pow2=False):
    v=v.double().abs().clamp_min(1e-12);v=(v.log()-v.log().mean())*alpha
    v=v.clamp(-math.log(8),math.log(8))
    if pow2:v=(v/math.log(2)).round()*math.log(2)
    return v.exp().float().double()


