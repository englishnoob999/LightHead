"""Independent offline ablation controls. Runtime interval arithmetic is unchanged."""
from dataclasses import dataclass
import re

@dataclass(frozen=True)
class QuantizationOptions:
    objective: str = 'l3'
    activation_weighting: bool = True
    diagonal_scaling: bool = True
    base_bits: int = 5

    def __post_init__(self):
        if self.objective not in ('l2','l3','l4','maxabs'):
            raise ValueError('quantization objective must be l2, l3, l4 or maxabs')
        if self.base_bits not in range(3,8):
            raise ValueError('base bit width must be in 3..7')

    @property
    def objective_name(self):
        return {'l2':'norm2','l3':'weighted_l3','l4':'norm4','maxabs':'norm2'}[self.objective]

    def variant(self, stages=3):
        if stages not in (1,2,3):raise ValueError('unsupported residual stages')
        base=f'progressive_int{self.base_bits}'
        base += {1:'_one_residual',2:'_two_residuals',3:''}[stages]
        if self == QuantizationOptions(base_bits=self.base_bits):
            return base
        return f'{base}__{self.objective}__{"rmsnorm" if self.activation_weighting else "uniform"}__{"diagonal" if self.diagonal_scaling else "identity"}'


def split_variant(variant):
    parts=variant.split('__')
    base = re.fullmatch(r'progressive_int([3-7])(?:_one_residual|_two_residuals)?', parts[0])
    if len(parts) == 1:
        options = QuantizationOptions(base_bits=int(base[1])) if base else QuantizationOptions()
        return variant, options
    if len(parts) != 4 or not base or parts[2] not in ('rmsnorm','uniform') or parts[3] not in ('diagonal','identity'):
        raise ValueError('invalid progressive ablation variant')
    return parts[0], QuantizationOptions(parts[1], parts[2]=='rmsnorm', parts[3]=='diagonal', int(base[1]))


def signed_maxabs(w,bits,group):
    """Single scale, no fitting. Preserve the same signed code range and FP16 scales."""
    import torch
    if w.ndim!=2 or w.shape[1]%group or not 2<=bits<=8:raise ValueError('invalid quantization geometry')
    x=w.double().reshape(len(w),-1,group);qmax=(1<<(bits-1))-1;qmin=-qmax-1
    s=(x.abs().amax(-1)/qmax).clamp(2**-24,65504).half()
    c=(x/s.double()[...,None]).round().clamp(qmin,qmax).int()
    return (c.double()*s.double()[...,None]).reshape_as(w),s,c.reshape_as(w)


def fit_proxy(gamma,enabled):
    import torch
    return gamma if enabled else torch.ones_like(gamma)


def certificate_diagonal(gamma,residual,enabled):
    import torch
    from lighthead.bounds.geometry.core import normal_diag,safe
    return normal_diag((safe(gamma.abs())/safe(residual)).sqrt(),pow2=True) if enabled else torch.ones_like(gamma)
