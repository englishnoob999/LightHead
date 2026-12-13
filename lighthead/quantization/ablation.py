"""Independent offline ablation controls. Runtime interval arithmetic is unchanged."""
from dataclasses import dataclass

@dataclass(frozen=True)
class QuantizationOptions:
    objective: str = 'l3'
    activation_weighting: bool = True
    diagonal_scaling: bool = True

    def __post_init__(self):
        if self.objective not in ('l2','l3','maxabs'):
            raise ValueError('quantization objective must be l2, l3 or maxabs')

    @property
    def objective_name(self):
        return 'weighted_l3' if self.objective=='l3' else 'norm2'

    def variant(self, stages=3):
        if stages not in (2,3):raise ValueError('unsupported residual stages')
        base='progressive_int5' if stages==3 else 'progressive_int5_two_residuals'
        if self==QuantizationOptions():return base
        return f'{base}__{self.objective}__{"rmsnorm" if self.activation_weighting else "uniform"}__{"diagonal" if self.diagonal_scaling else "identity"}'


def split_variant(variant):
    parts=variant.split('__')
    if len(parts)==1:return variant,QuantizationOptions()
    if len(parts)!=4 or parts[0] not in ('progressive_int5','progressive_int5_two_residuals') or parts[2] not in ('rmsnorm','uniform') or parts[3] not in ('diagonal','identity'):
        raise ValueError('invalid progressive INT5 ablation variant')
    return parts[0],QuantizationOptions(parts[1],parts[2]=='rmsnorm',parts[3]=='diagonal')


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
