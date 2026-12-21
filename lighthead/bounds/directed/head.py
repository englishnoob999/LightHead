"""New independently built metadata. No joint quantization empirical bound arrays reused."""
import torch
import triton as tr
from . import kernels as k

def upper_f32(x):
    # For nonnegative, exact binary64 dyadic envelope values only.
    y=x.float();return torch.where(y.double()<x,torch.nextafter(y,torch.full_like(y,float('inf'))),y).contiguous()

def norm(x):
    x=x.contiguous();d=x.shape[-1];out=torch.empty(x.shape[:-1],device=x.device,dtype=torch.float32)
    k.norm_rows[(out.numel(),)](x,out,d,tr.next_power_of_2(d),num_warps=4,enable_fp_fusion=False)
    return out
