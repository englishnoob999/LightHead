"""Experimental finite BF16 domain. No unconditional BF16 guarantee."""
MIN_ABS=2.**-45
MAX_ABS=2.**8
TEMP_MIN=2.**-20
TEMP_MAX=2.**20
MIN_BITS=(127-45)<<7
MAX_BITS=(127+8)<<7

def domain_mask(x):
    import torch
    bits=x.view(torch.int16).to(torch.int32)&32767
    return (bits==0)|((bits>=MIN_BITS)&(bits<=MAX_BITS))

def weight_domain_ok(w):
    import torch
    return w.dtype==torch.bfloat16 and w.ndim==2 and w.shape[1]<=65536 and all(bool(domain_mask(chunk).all()) for chunk in w.split(512))

def residual_envelope(mag,operations):
    import torch
    # Four FP64 subtractions of bounded dyadic terms; absolute rounding
    # allowance per subtraction, outward rounded even after the addition.
    return torch.nextafter(mag+operations*2.**-39,torch.full_like(mag,float('inf')))

def sanitize(x):
    import torch
    bad=(~domain_mask(x)).any()
    return torch.where(bad,torch.zeros_like(x),x),bad
