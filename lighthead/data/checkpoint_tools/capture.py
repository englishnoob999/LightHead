import hashlib, os, functools, inspect

import torch

def digest(t,chunk=4096):
    h=hashlib.sha256()
    for part in t.split(chunk,dim=0):
        a=part.detach().to(device='cpu').contiguous()
        h.update(a.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


