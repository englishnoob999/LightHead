"""Untimed CPU/GPU-compatible output audits."""
import torch

def candidate_metrics(ref,ids,vals,k0,recall_k=None):
    m,n=ref.shape;recall_k=recall_k or k0
    if ids.ndim==1:ids=ids[None,:].expand(m,-1)
    valid=(ids>=0)&(ids<n)&torch.isfinite(vals);safe=ids.clamp(0,n-1).long()
    # Candidate identities are checked independently of computed candidate logits.
    counts=torch.zeros((m,n),device=ref.device,dtype=torch.int32);counts.scatter_add_(1,safe,valid.to(torch.int32));mask=counts>0
    th=ref.topk(k0,dim=1).values[:,-1:];required=ref>=th;gold=ref.topk(recall_k,dim=1).indices
    r=ref.gather(1,safe);bad=int(((r.view(torch.int16)!=vals.contiguous().view(torch.int16))&valid).sum().item())
    return dict(cert_missing=int((required&~mask).sum().item()),head_bit_bad=bad,head_values=int(valid.sum().item()),candidates=float(mask.sum(1).float().mean().item()),topk_recalled=int(mask.gather(1,gold).sum().item()),duplicate_candidates=int((counts>1).sum().item()))

