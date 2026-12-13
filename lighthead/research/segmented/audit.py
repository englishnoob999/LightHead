"""Independent dense-reference audit of both actual graph and eager segments."""
from lighthead.core.segmented.spec import validate_counts

def audit_state(state,counts,segments,cap,ref,keys,vals,accepted,k):
    import torch
    ids,lower,upper,seed,t,center,err,traces,badflag=state
    ref=ref.flatten();n=ref.numel();c=validate_counts(counts,n,len(segments));tau=ref.topk(k).values[-1];t=t.reshape(())
    def num(x):return int(x.sum().item())
    def mask_ids(idx):
        idx=idx.flatten().long();valid=(idx>=0)&(idx<n);safe=idx[valid];mask=torch.zeros(n,device=ref.device,dtype=torch.bool);mask[safe]=True
        return mask,num(~valid)+safe.numel()-num(mask)
    sm,seed_bad=mask_ids(seed);seed_bad+=int(seed.numel()<k);truth=(ref>=tau)&~sm
    prev=None;list_bad=seed_bad;missing=0;trace_bad=0;stage_counts=[counts[0]];read_counts=[]
    for j,ct in enumerate(counts):
        curr,bad=mask_ids(ids[j][:ct]);list_bad+=bad+num(curr&sm);missing+=num(truth&~curr)
        if prev is not None:
            list_bad+=num(curr&~prev);lo,hi=segments[j-1];trace=traces[j-1]
            if hi-lo==1:
                read_counts.append(counts[j-1]);stage_counts.append(ct)
            elif trace is not None:
                ii=ids[j-1][:counts[j-1]].long();valid=(ii>=0)&(ii<n);ii=ii[valid];z=trace[ii];depth=z.abs();length=hi-lo
                trace_bad+=num((depth<1)|(depth>length)|((z>0)&(depth!=length)))
                survived,bad=mask_ids(ii[z>0]);trace_bad+=bad+num(survived^curr)
                for d in range(1,length+1):
                    read_counts.append(num(depth>=d));stage_counts.append(num((depth>d)|((depth==d)&(z>0))))
            else:
                read_counts.extend([counts[j-1]]+[None]*(hi-lo-1));stage_counts.extend([None]*(hi-lo-1)+[ct])
        prev=curr
    bounds_bad=num(lower.flatten()>ref)+num(upper.flatten()<ref)
    nonfinite=sum(num(~torch.isfinite(z)) for z in (lower,upper,center,err))+int(not bool(torch.isfinite(t).item()))
    threshold_bad=int(not bool((t<=tau).item()))
    expected=((upper.flatten()>=t)|~torch.isfinite(upper.flatten()))&~sm;list_bad+=num(prev^expected)
    flag_bad=int(int(badflag.item())!=0 and c<=cap and nonfinite==0)
    accept_bad=int(bool(accepted)!=(c<=cap and nonfinite==0 and int(badflag.item())==0))
    packed_bad=0;value_bad=0
    if accepted:
        keys=keys.flatten().long();vals=vals.flatten();active=keys!=n;km,bad=mask_ids(keys[active]);packed_bad=bad+num(km^(prev|sm))+num(~active&~torch.isneginf(vals));valid=active&(keys>=0)&(keys<n);value_bad=num(vals[valid].view(torch.int16)!=ref[keys[valid]].view(torch.int16))
    out=dict(stage_list_bad=list_bad,stage_missing_topk=missing,actual_bounds_bad=bounds_bad,actual_nonfinite=nonfinite,threshold_bad=threshold_bad,trace_bad=trace_bad,flag_bad=flag_bad,accept_policy_bad=accept_bad,packed_bad=packed_bad,packed_value_bad=value_bad)
    out['total_bad']=sum(out.values())
    return out,stage_counts,read_counts
