"""New independently built metadata. No joint quantization empirical bound arrays reused."""
import torch
import triton as tr
from . import kernels as k

def upper_f32(x):
    # For nonnegative, exact binary64 dyadic envelope values only.
    y=x.float();return torch.where(y.double()<x,torch.nextafter(y,torch.full_like(y,float('inf'))),y).contiguous()

def norm(x,out=None):
    x=x.contiguous();d=x.shape[-1]
    if out is None:out=torch.empty(x.shape[:-1],device=x.device,dtype=torch.float32)
    elif out.shape!=x.shape[:-1] or out.device!=x.device or out.dtype!=torch.float32 or not out.is_contiguous():
        raise ValueError('norm output geometry')
    k.norm_rows[(out.numel(),)](x,out,d,tr.next_power_of_2(d),num_warps=4,enable_fp_fusion=False)
    return out
