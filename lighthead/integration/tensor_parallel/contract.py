"""Conservative TP2 contract. No model-specific capacity table."""
def geometry(c):
    from lighthead.integration.vllm.contract import validate_config,QWEN4_TYPES
    if c.get('model_type') in QWEN4_TYPES:raise ValueError('Qwen3.8/Qwen4 LightHead TP2 is not qualified')
    n,d=validate_config(c)
    if n%128:raise ValueError('TP2 requires real vocabulary shards aligned to 64 rows')
    return n,d,n//2

def choose_cap(caps,m,seed_count,requested):
    caps=sorted(set(caps));seed=next((v for v in caps if v>=m*seed_count),None)
    cap=next((v for v in caps if v>=requested),None)
    if seed is None or cap is None:raise ValueError('no qualified seed/final capacity')
    return seed,cap

def global_unsafe(z,k):
    # Top-k+1 values detect all ties in the top-k or at its boundary.
    # A tie wholly below cutoff cannot affect native top-p sorting.
    import torch
    v=z.topk(k+1,dim=-1,sorted=True).values
    return (~torch.isfinite(v[:,:k])).any() | (v[:,:k]==v[:,1:]).any()

def split_unsafe(raw,filtered,k):
    # Native sort may be unstable. If its top-p cutoff splits a finite equal
    # value group, the sparse input can choose different token IDs.
    import torch
    kept=torch.isfinite(filtered)
    low=torch.where(kept,raw,torch.inf).amin(dim=-1)
    high=torch.where(~kept,raw,-torch.inf).amax(dim=-1)
    # Require at least one retained finite value. NaNs/+inf always force stock.
    return ((~torch.isfinite(low)) | (high>=low) | (torch.isnan(raw)|torch.isposinf(raw)|torch.isnan(filtered)|torch.isposinf(filtered)).any(dim=-1)).any()

def validate_evidence(record,key,ms,min_batches):
    if record.get('key')!=key or record.get('complete') is not True or record.get('bad')!=0:raise RuntimeError('missing/stale TP2 audit evidence')
    for m in ms:
        q=record.get('shapes',{}).get(str(m),{})
        if q.get('audited',0)<min_batches or q.get('sparse',0)<1 or q.get('sparse_global_fast',0)<1 or q.get('both_sparse_global_fast',0)<1 or q.get('compact_certified',0)<1:raise RuntimeError(f'insufficient rank audit coverage M={m}')
    return record['shapes']


def centralized_fallback(route,sparse_ranks):
    """Only certified or candidate-native sampling with both shards valid commits."""
    return route not in (0,1) or sparse_ranks!=2
