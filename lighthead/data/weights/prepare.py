import argparse, json, hashlib

import torch

def load_model(model,device='cuda'):
    from safetensors import safe_open
    from lighthead.integration.vllm.contract import checkpoint_tensor,checkpoint_head_name,text_config
    root_cfg=json.loads((model/'config.json').read_text());cfg=text_config(root_cfg);v=int(cfg['vocab_size'])
    file,key=checkpoint_tensor(model,root_cfg,checkpoint_head_name(root_cfg))
    digest=hashlib.sha256()
    with safe_open(str(file),framework='pt',device='cpu') as f:
        view=f.get_slice(key);n,k=view.get_shape()
        if view.get_dtype() not in ('F16','BF16','F32'):raise ValueError('floating LM head required')
        w=torch.empty((n,k),dtype=torch.float16,device=device)
        if n<v or k!=int(cfg['hidden_size']):raise ValueError('checkpoint/config shape mismatch')
        for lo in range(0,n,4096):
            z=view[lo:lo+4096].half().contiguous();digest.update(z.numpy().tobytes());w[lo:lo+len(z)].copy_(z)
    return w,dict(n=n,k=k,vocab=v,dtype='torch.float16',sha256_fp16=digest.hexdigest())


