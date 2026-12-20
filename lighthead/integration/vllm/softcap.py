"""Experimental FP16/BF16 Gemma4 softcap adapter (vLLM 0.34).
Raw interval proofs stay in the raw LM Head domain. Expand the threshold
to the first native 16-bit value on the same rounded softcap plateau, so a token
tied at the transformed cutoff cannot be pruned merely due to rounding.
"""
import math
import torch


class Softcap16:
    def __init__(self, cap, device, dtype=torch.float16):
        if dtype not in (torch.float16,torch.bfloat16):
            raise ValueError('softcap requires FP16 or BF16 logits')
        self.dtype=dtype
        if not math.isfinite(cap) or cap<=0:
            raise ValueError('invalid Gemma logit softcap')
        self.cap=float(cap)
        # Enumerate every finite native 16-bit value on the actual device. The mapping
        # includes the intermediate native dtype roundings of stock vLLM 0.34.0.
        bits=torch.arange(65536,device=device,dtype=torch.int32).to(torch.int16)
        values=bits.view(dtype)
        raw=torch.sort(values[torch.isfinite(values)].float()).values.contiguous()
        capped=self.transform(raw.to(dtype)).float().contiguous()
        if not bool(torch.isfinite(capped).all()) or bool((capped[1:]<capped[:-1]).any()):
            raise ValueError('nonmonotone or nonfinite 16-bit softcap table')
        first=torch.searchsorted(capped,capped,right=False)
        self.raw=raw
        self.lower=raw[first].contiguous()

    def transform(self, logits):
        # Match the three stock operations, including intermediate native dtype casts.
        return torch.tanh(logits/self.cap)*self.cap

    def compact(self, logits, keys, vocab):
        # Invalid packet entries are -inf sentinels, not real vocabulary rows.
        return torch.where((keys>=0)&(keys<vocab),self.transform(logits),-torch.inf)

    def widen(self, threshold):
        idx=torch.searchsorted(self.raw,threshold.contiguous(),right=False)
        # A threshold outside the representable finite domain must never be
        # increased. The existing interval validity checks handle nonfinite.
        widened=self.lower[idx.clamp(0,self.raw.numel()-1)]
        # Preserve the +inf sentinel used by dynamic K>seed_count, and
        # leave nonfinite error handling to the existing validity checks.
        return torch.where(torch.isfinite(threshold),torch.minimum(threshold,widened),threshold)


class FP16Softcap(Softcap16):
    """Compatibility name for the existing FP16 adapter."""
    def __init__(self, cap, device):
        super().__init__(cap,device,torch.float16)
