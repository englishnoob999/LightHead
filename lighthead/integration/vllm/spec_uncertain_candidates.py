"""Candidate-level rescue opportunity, diagnostic only.

For a complete interval packet, kth-largest lower endpoint L is a safe
cutoff: at least k true scores >= L. Every candidate with upper < L can
be excluded (strict inequality keeps ties). A remaining score is uncertain
if the interval does not collapse to the same finite nonzero FP16 value.
Counting uncertain candidates does not authorize a new Native projection
descriptor or prove that the existing rescue kernel would be faster.
"""
import math
import struct


def point_certified(lo,hi):
    if not math.isfinite(lo) or lo!=hi or lo==0:return False
    try:return struct.unpack('<e',struct.pack('<e',lo))[0]==lo
    except (OverflowError,struct.error):return False


def summarize(keys,lower,upper,meta,ks,pending,union,n):
    m=len(meta)
    if not all(len(z)==m for z in (keys,lower,upper,ks,pending,union)):
        raise ValueError('interval diagnostic row geometry')
    out=dict(unc_rows=m,unc_pending_rows=0,unc_union_rows=0,
        unc_complete_rows=0,unc_ineligible_union_rows=0,unc_no_ambiguous_rows=0,
        unc_total_candidates=0,unc_potential_candidates=0,unc_ambiguous_candidates=0,
        unc_full_union_ids=0,unc_ambiguous_union_ids=0,unc_max_per_row=0)
    all_ids=set();amb_ids=set()
    for i,(complete,count) in enumerate(meta):
        if pending[i]:out['unc_pending_rows']+=1
        if not union[i]:continue
        out['unc_union_rows']+=1
        k=int(ks[i]);count=int(count)
        if (not complete or not 1<=k<=count<=min(len(keys[i]),len(lower[i]),len(upper[i]))):
            out['unc_ineligible_union_rows']+=1;continue
        ids=keys[i][:count];lo=lower[i][:count];hi=upper[i][:count]
        if (len(set(ids))!=count or any(not 0<=j<n for j in ids)
                or any(not math.isfinite(l) or not math.isfinite(u) or l>u for l,u in zip(lo,hi))):
            out['unc_ineligible_union_rows']+=1;continue
        out['unc_complete_rows']+=1
        cutoff=sorted(lo,reverse=True)[k-1]
        potential=[j for j in range(count) if hi[j]>=cutoff]
        uncertain=[ids[j] for j in potential if not point_certified(lo[j],hi[j])]
        out['unc_total_candidates']+=count
        out['unc_potential_candidates']+=len(potential)
        out['unc_ambiguous_candidates']+=len(uncertain)
        out['unc_max_per_row']=max(out['unc_max_per_row'],len(uncertain))
        if not uncertain:out['unc_no_ambiguous_rows']+=1
        all_ids.update(ids);amb_ids.update(uncertain)
    out['unc_full_union_ids']=len(all_ids);out['unc_ambiguous_union_ids']=len(amb_ids)
    return out


def collect(path,m):
    buffers=getattr(path,'spec_interval_diagnostic',None)
    if buffers is None:return {}
    pending=getattr(path,'spec_interval_pending',None)
    union=getattr(path,'spec_interval_union',None)
    if pending is None or union is None:return {}
    keys,lo,hi,meta=buffers
    return summarize(keys[:m].tolist(),lo[:m].tolist(),hi[:m].tolist(),
        meta[:m].tolist(),path.spec_k[:m].tolist(),pending[:m].tolist(),union[:m].tolist(),path.n)
