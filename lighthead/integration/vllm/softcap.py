"""Experimental fixed-shape FP16 Gemma4 softcap adapter (vLLM 0.34).
Raw interval proofs stay in the raw LM Head domain. Expand the threshold
to the first FP16 value on the same rounded softcap plateau, so a token
tied at the transformed cutoff cannot be pruned merely due to rounding.
"""
import math
import torch


class FP16Softcap:
    def __init__(self, cap, device):
        if not math.isfinite(cap) or cap<=0:
            raise ValueError('invalid Gemma logit softcap')
        self.cap=float(cap)
        # Enumerate every finite FP16 value on the actual device. The mapping
        # includes the intermediate FP16 roundings of stock vLLM 0.34.0.
        bits=torch.arange(65536,device=device,dtype=torch.int32).to(torch.int16)
        values=bits.view(torch.float16)
        raw=torch.sort(values[torch.isfinite(values)].float()).values.contiguous()
        capped=self.transform(raw.half()).float().contiguous()
        if not bool(torch.isfinite(capped).all()) or bool((capped[1:]<capped[:-1]).any()):
            raise ValueError('nonmonotone or nonfinite FP16 softcap table')
        first=torch.searchsorted(capped,capped,right=False)
        self.raw=raw
        self.lower=raw[first].contiguous()

    def transform(self, logits):
        # Match the three stock operations, including intermediate FP16 casts.
        return torch.tanh(logits/self.cap)*self.cap

    def compact(self, logits, keys, vocab):
        # Invalid packet entries are -inf sentinels, not real vocabulary rows.
        return torch.where((keys>=0)&(keys<vocab),self.transform(logits),-torch.inf)

    def widen(self, threshold):
        idx=torch.searchsorted(self.raw,threshold.contiguous(),right=False)
        # A threshold outside the representable finite domain must never be
        # increased. The existing interval validity checks handle nonfinite.
        widened=self.lower[idx.clamp(0,self.raw.numel()-1)]
        return torch.minimum(threshold,widened)
