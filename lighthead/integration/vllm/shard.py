"""Pad ONLY the approximate Humming payload, never the native shard reference.
Padding repeats the last finite real row to avoid degenerate zero quantization
scales. NativeRescoreHead.candidates truncates Humming logits before seed selection. All
row-indexed certificate data and the FP16 reference are sliced to real rows.
"""
def padded_rows(n,align=128):
    if n<1 or align<1:raise ValueError('invalid geometry')
    return ((n+align-1)//align)*align

def build_shard_head(w,asset,variant,ctas=512,warps=4,pipeline="optimized",seed_backend="hierarchical",memory_guard=None):
    import torch
    from lighthead.native.lt_backend.head import NativeRescoreHead
    n,d=w.shape;p=padded_rows(n)
    wp=torch.cat((w,w[-1:].expand(p-n,d)),dim=0).contiguous() if p!=n else w
    h=NativeRescoreHead(wp,asset,variant,256,9,3,ctas,'humming',pipeline=pipeline,warps=warps,seed_backend=seed_backend,memory_guard=memory_guard)
    if p!=n:
        if h.n!=p or h.w.shape!=(p,d) or h.wn.shape[0]!=p or h.r0.shape[0]!=p or any(q.shape[0]!=p for q in h.qns) or any(t.shape[0]!=p for plane in h.planes for t in plane[:4]):raise RuntimeError('unexpected approximate pad metadata')
        h.w=w;h.n=n;h.wn=h.wn[:n].contiguous();h.qns=[z[:n].contiguous() for z in h.qns];h.qn=h.qns[0];h.r0=h.r0[:n].contiguous();h.planes=[tuple(t[:n].contiguous() for t in plane[:4])+tuple(plane[4:]) for plane in h.planes]
        if hasattr(h,'ids'):h.ids=h.ids[:n].contiguous()
    return h,p
