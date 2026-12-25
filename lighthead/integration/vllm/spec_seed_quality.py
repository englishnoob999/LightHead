"""Untimed same-state comparison of seed hints, not a sampling certificate.

Use one coarse matrix and one Native full-head matrix for every selector.
Raw kth native logit among selected IDs is a proxy for tightness: the actual
proof uses the certified lower endpoints computed by project_seed_bounds.
Never write live graph state, change the selected output, or include these
extra projections in reported graph/Stock timing.
"""

def compare(path,hidden,runner):
    import torch
    from lighthead.native.lt_backend.tile_max_seed import tile_max_seed_ids
    h=path.head;m=hidden.shape[0];s=path.seed_count;k=h.sample_k
    if path.m<64 or path.x.dtype!=torch.float16 or not 1<=k<=s:
        return {}
    # Recompute from the captured bucket (including its original padding).
    # Recompute native logits because rejection sampling can mutate them.
    y=h.project_coarse(path.x.index_select(1,h.perm).contiguous())[:,:h.n].contiguous()
    stock=runner.model_state.compute_sample_logits(hidden)
    if stock.shape[0]!=m or stock.shape[1]<h.n:return {}
    stock=stock[:,:h.n]
    native=y.topk(s,dim=1).indices[:m]
    base=stock.gather(1,native).float().topk(k,dim=1).values[:,-1]
    valid=torch.isfinite(y[:m]).all(dim=1)&torch.isfinite(stock).all(dim=1)
    values={}
    for r in (1,2,4):
        bad=torch.zeros(path.m,device=y.device,dtype=torch.int32)
        ids=tile_max_seed_ids(y,s,bad,per_tile=r)[:m]
        cutoff=stock.gather(1,ids).float().topk(k,dim=1).values[:,-1]
        ok=valid&(bad[:m]==0)&torch.isfinite(cutoff)&torch.isfinite(base)
        overlap=(ids[:,:,None]==native[:,None,:]).any(dim=-1).float().mean(dim=-1)
        prefix=f'seed_r{r}_'
        count=int(ok.sum().item())
        values[prefix+'valid_rows']=count
        # Store row-weighted totals; divide by total valid rows in report.
        values[prefix+'overlap_sum']=float(overlap[ok].sum().item())
        values[prefix+'gap_sum']=float((base[ok]-cutoff[ok]).sum().item())
        values[prefix+'worse_rows']=int(((cutoff<base)&ok).sum().item())
    return values
