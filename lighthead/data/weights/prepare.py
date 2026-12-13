import argparse, json, hashlib

import torch

def load_model(model,device='cuda'):
    from safetensors import safe_open
    cfg=json.loads((model/'config.json').read_text());cfg=cfg.get('text_config',cfg);v=int(cfg['vocab_size']);key='lm_head.weight'
    index=model/'model.safetensors.index.json'
    file=json.loads(index.read_text())['weight_map'][key] if index.exists() else 'model.safetensors'
    digest=hashlib.sha256()
    with safe_open(str(model/file),framework='pt',device='cpu') as f:
        view=f.get_slice(key);n,k=view.get_shape();w=torch.empty((n,k),dtype=torch.float16,device=device)
        if n<v or k!=int(cfg['hidden_size']):raise ValueError('checkpoint/config shape mismatch')
        for lo in range(0,n,4096):
            z=view[lo:lo+4096].half().contiguous();digest.update(z.numpy().tobytes());w[lo:lo+len(z)].copy_(z)
    return w,dict(n=n,k=k,vocab=v,dtype='torch.float16',sha256_fp16=digest.hexdigest())


