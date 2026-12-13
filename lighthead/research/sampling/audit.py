"""Independent dense reference on actual graph center/norm/seed; never timed."""
import torch
import triton as tr
from lighthead.bounds.directed import kernels as ref
from lighthead.bounds.directed.audit import audit_stages,fp64_audit
from lighthead.native.qualification_tools.dispatch import bits_bad

def dense_certificate(path):
    st=path.state;h=path.head;x=path.x;m,n=path.m,path.n;dev=x.device;d=h.d
    if path.legacy is not None:return h.candidates(x,path.seed_cap,path.seed_count,True),{}
    sm=torch.zeros((m,n),device=dev,dtype=torch.bool);sm.scatter_(1,st['seed'],True)
    zl=torch.empty((m,n),device=dev,dtype=torch.float32);zh=torch.empty_like(zl);lo=torch.empty_like(zl);hi=torch.empty_like(zl);bad=torch.zeros(1,device=dev,dtype=torch.int32)
    ref.initial[(tr.cdiv(n,64),m)](st['center'],h.qn,h.wn,h.r0,st['an'],st['hn'],zl,zh,lo,hi,bad,n,h.ng,tr.next_power_of_2(h.ng),h.acc,64,False,num_warps=4,enable_fp_fusion=False)
    src=torch.empty((m,n),device=dev,dtype=torch.int32);ct=torch.zeros(m,device=dev,dtype=torch.int32);t=st['threshold']
    def compact():
        ct.zero_();ref.compact[(tr.cdiv(n,256),m)](hi,sm,t,src,ct,bad,n,256,num_warps=4)
    compact();stages=[(lo.clone(),hi.clone(),ct.clone())];initial_bad=0;interval_bad=0
    for i in range(m):
        c=int(st['initial'][i].item())
        if not 0<=c<=h.initial_capacity:continue # overflow must route stock; separate audit
        ids=st['initial_ids'][i,:c].long()
        if bool(((ids<0)|(ids>=n)).any()):initial_bad+=1;continue
        expected=(hi[i]>=t[i])&~sm[i];seen=torch.zeros_like(expected);seen.scatter_(0,ids,True)
        initial_bad+=int((seen!=expected).sum().item())+c-int(seen.sum().item())
        interval_bad+=int(((st['initial_lower'][i,:c]!=lo[i,ids])|(st['initial_upper'][i,:c]!=hi[i,ids])).sum().item())
    for p,s,r,b in h.planes:
        ref.refine[(h.ctas,m)](st['hp'],st['an'],st['hn'],src,ct,p,s,r,h.wn,zl,zh,lo,hi,t,bad,n,d,h.g,h.ng,b,h.acc,tr.next_power_of_2(d),tr.next_power_of_2(h.ng),h.ctas,num_warps=4,enable_fp_fusion=False)
        compact();stages.append((lo.clone(),hi.clone(),ct.clone()))
    mask=(hi>=t[:,None])|sm
    # Different valid reduction trees can yield slightly different retained sets.
    # Report differences as diagnostics; inclusion and actual retained bits are hard gates.
    good=int(path.route.item())==1
    return dict(stages=stages,seed_mask=sm,threshold=t,lower=lo,upper=hi,mask=mask),dict(compact_initial_list_bad=initial_bad,compact_initial_interval_bad=interval_bad,compact_reference_mask_delta=int((mask!=path.mask()).sum().item()) if good else 0,reference_bad=int(bad.item()))

def audit(path,stock,filtered,token,fp64=False):
    mask=path.mask();route=int(path.route.item());st=path.state;ref,stats=dense_certificate(path)
    kth=stock.topk(path.head.sample_k,dim=1).values[:,-1:]
    out=path.head_output();retained=mask if route else torch.ones_like(mask)
    keys=path.keys;valid=(keys>=0)&(keys<path.n);seen=torch.zeros_like(mask)
    for i in range(path.m):seen[i,keys[i,valid[i]].long()]=True
    stats.update(audit_stages(ref,stock,path.head.sample_k))
    stats.update(head_missing=int(((stock>=kth)&~mask).sum().item()) if route else 0,
        threshold_bad=int((st['threshold']>kth.flatten().float()).sum().item()),seed_bound_bad=int(((stock.gather(1,st['seed']).float()<st['seed_lower'])|(stock.gather(1,st['seed']).float()>st['seed_upper'])).sum().item()),
        head_bits_bad=bits_bad(out[retained].contiguous(),stock[retained].contiguous()),head_extra_bad=int((~mask&~torch.isneginf(out)).sum().item()) if route else 0,
        packed_bad=(int((seen!=mask).sum().item())+int(valid.sum().item())-int(seen.sum().item())) if route else 0,
        route_bad=int(route not in (0,1) or (route and int(path.bad.item())!=0)),
        filter_bits_bad=int((path.sampler.materialize(keys).contiguous().view(torch.int32)!=filtered.contiguous().view(torch.int32)).sum().item()),token_bad=int((path.sampler.token!=token).sum().item()))
    if fp64:stats.update(fp64_audit(path.x,path.head.w,stock,ref))
    return stats

def audit_snapshots(st,stock,h):
    """Audit-only compact graph trace: check actual directed endpoints per stage."""
    bad=monotone=0;ml,mu,fl,fu=st['snapshots']
    for i in range(stock.shape[0]):
        c=int(st['initial'][i].item())
        if not 0<=c<=h.initial_capacity:continue
        ids=st['initial_ids'][i,:c].long();z=stock[i,ids].float();l=st['initial_lower'][i,:c];u=st['initial_upper'][i,:c]
        for ll,uu in ((ml[i,:c],mu[i,:c]),(fl[i,:c],fu[i,:c])):
            bad+=int(((z<ll)|(z>uu)|~torch.isfinite(ll)|~torch.isfinite(uu)|(ll>uu)).sum().item())
            monotone+=int(((ll<l)|(uu>u)).sum().item());l,u=ll,uu
    return dict(compact_stage_bound_bad=bad,compact_stage_monotone_bad=monotone)
