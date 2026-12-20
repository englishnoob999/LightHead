"""Untimed audit of TP2 query packets on the exact native hidden rows.

The packet is decoded before temperature or sampler filtering. Native
cutoff ties are reported separately from genuine top-k value losses.
"""
import torch
import torch.distributed as dist


# Per-query metrics. Local-shard counters are summed across ranks; other
# metrics are conservatively unioned (max per row) across both observers.
FIELDS=(
    'shadow_topk_checked_rows',
    'shadow_topk_id_missing','shadow_topk_id_missing_rows',
    'shadow_topk_strict_missing','shadow_topk_strict_missing_rows',
    'shadow_topk_tie_shortfall','shadow_topk_tie_shortfall_rows',
    'shadow_topk_cutoff_ties_missing','shadow_topk_cutoff_ties_missing_rows',
    'shadow_packet_topk_wrong_rows','shadow_packet_invalid_rows',
    'shadow_reference_invalid_rows',
    'shadow_mask_checked_rank_rows','shadow_mask_missing','shadow_mask_missing_rows',
    'shadow_threshold_violation_rows',
    'shadow_retained_logits','shadow_retained_logit_bit_mismatch',
    'shadow_retained_logit_value_mismatch','shadow_logit_max_abs_error',
)
LOCAL_SUM=frozenset(('shadow_mask_checked_rank_rows','shadow_mask_missing'))
MAX_FIELDS=frozenset(('shadow_logit_max_abs_error',))
FAIL_FIELDS=(
    'shadow_topk_strict_missing_rows','shadow_topk_tie_shortfall_rows',
    'shadow_packet_topk_wrong_rows','shadow_packet_invalid_rows',
    'shadow_reference_invalid_rows','shadow_mask_missing_rows',
    'shadow_threshold_violation_rows',
)


def audit_rows(ref,packet,sampler_keys,k,cap,rank,local_state,*,raw_ref=None,softcap=None):
    """Return (M,len(FIELDS)) float64 counts/errors, independent of sampler."""
    m,n=ref.shape
    raw_ref=ref if raw_ref is None else raw_ref
    if raw_ref.shape!=ref.shape or raw_ref.dtype!=ref.dtype:raise ValueError('raw reference geometry')
    if n%2 or ref.dtype not in (torch.float16,torch.bfloat16) or not 1<=k<=cap<=n//2:
        raise ValueError('invalid TP2 reference geometry')
    if tuple(packet.shape)!=(m,2*(cap+1)) or packet.dtype!=torch.int64:
        raise ValueError('invalid compact packet geometry')
    p=packet.reshape(m,2,cap+1)
    words=p[:,:,1:].contiguous().reshape(m,2*cap)
    keys=(words>>16)
    scores=(words&65535).to(torch.int16).contiguous().view(ref.dtype)
    ranks=torch.arange(2,device=ref.device).repeat_interleave(cap)[None,:]
    valid=(keys>=ranks*(n//2))&(keys<(ranks+1)*(n//2))&torch.isfinite(scores)
    pad=(keys==n)&torch.isneginf(scores)
    ids=keys.clamp(0,n-1)
    reference=ref.gather(1,ids)
    raw_reference=raw_ref.gather(1,ids)
    capped_scores=softcap.compact(scores,keys,n) if softcap is not None else scores
    sorted_keys=torch.where(valid,keys,n).sort(1).values
    duplicates=((sorted_keys[:,1:]==sorted_keys[:,:-1])&(sorted_keys[:,1:]<n)).any(1)
    packet_bad=(~(valid|pad)).any(1)|duplicates
    packet_bad|=(~((p[:,:,0]>=1)&(p[:,:,0]<=3))).any(1)
    packet_bad|=(valid.reshape(m,2,cap).sum(2)<k).any(1)
    packet_bad|=(torch.where(valid,keys,n)!=sampler_keys.long()).any(1)

    topv,topi=ref.topk(k,dim=1)
    threshold=topv[:,-1:]
    ref_bad=(~torch.isfinite(topv)).any(1)|torch.isnan(ref).any(1)
    id_missing=(~((topi[:,:,None]==keys[:,None,:])&valid[:,None,:]).any(2)).sum(1)
    # Strict-above-cutoff entries must all appear. Tied entries may differ
    # in identity, but enough equal-valued entries must remain to fill K.
    # Avoid a full-vocabulary sort: every strictly greater entry is in topv.
    strict_ref=(topv>threshold).sum(1)
    strict_packet=(valid&(reference>threshold)).sum(1)
    tie_packet=(valid&(reference==threshold)).sum(1)
    strict_missing=(strict_ref-strict_packet).clamp_min(0)
    tie_shortfall=(k-strict_ref-tie_packet).clamp_min(0)
    # Native filtering can keep all equal cutoff scores, even beyond K.
    # Expose omitted ties independently of the relaxed K-value verdict.
    ties_missing=((ref==threshold).sum(1)-tie_packet).clamp_min(0)
    # Re-rank the packet by its *computed* FP16 scores; compare native
    # values of the selected IDs to topv. Cutoff ties are value-equivalent.
    slots=torch.where(valid,capped_scores,-torch.inf).topk(k,dim=1).indices
    chosen_ref=reference.gather(1,slots).sort(1,descending=True).values
    top_wrong=(chosen_ref!=topv).any(1)|(~valid.gather(1,slots)).any(1)

    local_ref=ref[:,rank*(n//2):(rank+1)*(n//2)]
    raw_threshold=raw_ref.topk(k,dim=1).values[:,-1].float()
    if softcap is not None:raw_threshold=softcap.widen(raw_threshold)
    mask=local_state['mask'];bad=local_state['bad'];cut=local_state['threshold']
    if mask.shape!=local_ref.shape or bad.shape!=(m,) or cut.shape!=(m,):
        raise ValueError('invalid local screening audit geometry')
    # Only certify masks actually used for sparse packets. Rank-local
    # dense rescue can legitimately recover an invalid screening result.
    mask_used=(p[:,rank,0]<=2)&(p[:,rank,0]>=1)&(bad==0)
    mask_missing=((local_ref>=threshold)&~mask&mask_used[:,None]).sum(1)
    threshold_bad=mask_used&((cut>raw_threshold)|~torch.isfinite(cut))

    numeric=valid&(scores!=raw_reference)
    bits=valid&(scores.contiguous().view(torch.int16)!=raw_reference.contiguous().view(torch.int16))
    err=torch.where(valid,(scores.float()-raw_reference.float()).abs(),0.)
    err=torch.nan_to_num(err,nan=float('inf'),posinf=float('inf')).amax(1)
    metrics=(torch.ones_like(id_missing),id_missing,id_missing>0,
             strict_missing,strict_missing>0,tie_shortfall,tie_shortfall>0,
             ties_missing,ties_missing>0,top_wrong,packet_bad,ref_bad,mask_used,mask_missing,mask_missing>0,
             threshold_bad,valid.sum(1),bits.sum(1),numeric.sum(1),err)
    return torch.stack([v.to(torch.float64) for v in metrics],dim=1)


def audit_packet(ref,packet,sampler_keys,k,cap,rank,local_state,group,*,raw_ref=None,softcap=None):
    rows=audit_rows(ref,packet,sampler_keys,k,cap,rank,local_state,raw_ref=raw_ref,softcap=softcap)
    peers=[torch.empty_like(rows) for _ in range(2)]
    dist.all_gather(peers,rows,group=group)
    both=torch.maximum(peers[0],peers[1])
    for i,name in enumerate(FIELDS):
        if name in LOCAL_SUM:both[:,i]=peers[0][:,i]+peers[1][:,i]
    totals=both.sum(0).tolist()
    maxima=both.amax(0).tolist()
    return {name:(float(maxima[i]) if name in MAX_FIELDS else int(totals[i]))
            for i,name in enumerate(FIELDS)}


def merge_stats(stats,counts):
    for name,value in counts.items():
        if name in MAX_FIELDS:stats[name]=max(stats.get(name,0.),value)
        else:stats[name]=stats.get(name,0)+value
