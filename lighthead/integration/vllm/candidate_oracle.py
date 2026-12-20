"""Untimed dense reference diagnostics for the TP1 candidate pipeline.

Called only after diagnostic CUDA event timing. Never used by normal replay,
qualification, candidate pruning, or token sampling.
"""

ORACLE_METRICS=(
    'oracle_capacity_count','oracle_capacity_overflow_count','oracle_head_bad_count',
    'oracle_domain_bad_count','oracle_skipped_count',
    'oracle_raw_topk_union_count','oracle_capped_topk_union_count',
    'oracle_raw_topk_plus_seed_union_count','oracle_capped_topk_plus_seed_union_count',
    'oracle_seed_exact_raw_union_count','oracle_seed_lower_raw_union_count',
    'oracle_widened_raw_union_count','oracle_missing_required_rows_count',
    'oracle_seed_slack_mean','oracle_certificate_slack_mean','oracle_softcap_slack_mean',
    'oracle_threshold_violation_rows_count',
)


def compare(raw,state,k,softcap=None):
    """All union sizes use actual queries, not padded rows.

    Raw/capped top-k support includes all ties. Intermediate union sizes
    include unconditional seed IDs so they can be compared to packed_union.
    """
    import torch
    z=raw.float()
    m,n=z.shape
    seed=state['seed'][:m].long()
    lower=state['seed_lower'][:m].float()
    threshold=state['threshold'][:m].float()
    if not (1<=k<=seed.shape[1]<=n and bool(torch.isfinite(z).all())
            and bool(((seed>=0)&(seed<n)).all())
            and bool(torch.isfinite(lower).all()) and bool(torch.isfinite(threshold).all())):
        return {'oracle_skipped_count':1}
    kth=z.topk(k,dim=1).values[:,-1:]
    raw_required=z>=kth
    capped=softcap.transform(raw).float() if softcap is not None else z
    cap_kth=capped.topk(k,dim=1).values[:,-1:]
    required=capped>=cap_kth
    seeds=torch.zeros_like(raw_required).scatter_(1,seed,True)
    seed_kth=z.gather(1,seed).topk(k,dim=1).values[:,-1:]
    pre=lower.topk(k,dim=1).values[:,-1:]
    post=threshold[:,None]
    def union(mask):
        return mask.any(dim=0).sum()
    # The raw cutoff without the conservative seed interval or softcap.
    # These nested reference counts isolate seed selection, rounding/error
    # allowance, then softcap widening, from residual interval overreach.
    metrics={
        'oracle_raw_topk_union_count':union(raw_required),
        'oracle_capped_topk_union_count':union(required),
        'oracle_raw_topk_plus_seed_union_count':union(raw_required|seeds),
        'oracle_capped_topk_plus_seed_union_count':union(required|seeds),
        'oracle_seed_exact_raw_union_count':union((z>=seed_kth)|seeds),
        'oracle_seed_lower_raw_union_count':union((z>=pre)|seeds),
        'oracle_widened_raw_union_count':union((z>=post)|seeds),
        'oracle_missing_required_rows_count':(required&~state['mask'][:m].bool()).any(dim=1).sum(),
        'oracle_seed_slack_mean':(kth-seed_kth).clamp_min(0).mean(),
        'oracle_certificate_slack_mean':(seed_kth-pre).clamp_min(0).mean(),
        'oracle_softcap_slack_mean':(pre-post).clamp_min(0).mean(),
        'oracle_threshold_violation_rows_count':((pre>seed_kth)|(post>pre)).sum(),
    }
    values=torch.stack([v.double() for v in metrics.values()]).cpu().tolist()
    return dict(oracle_skipped_count=0,**dict(zip(metrics,values)))


def observe(path,m,raw_projection):
    """Run the real stock raw projection on the capture shape, then slice."""
    domain=path.state.get('domain_bad')
    domain_bad=bool(domain.item()) if domain is not None else False
    out={'oracle_capacity_count':path.capmax,
         'oracle_capacity_overflow_count':int(int(path.packed_count.item())>path.capmax),
         'oracle_head_bad_count':int(bool(path.bad.item())),
         'oracle_domain_bad_count':int(domain_bad)}
    if domain_bad:
        out['oracle_skipped_count']=1
        return out
    raw=raw_projection(path.x)
    if raw is None or raw.shape!=(path.m,path.n) or raw.dtype!=path.x.dtype:
        raise RuntimeError('candidate oracle projection changed shape or dtype')
    out.update(compare(raw[:m],path.state,path.head.sample_k,getattr(path.head,'softcap',None)))
    return out
