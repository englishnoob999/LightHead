"""Weight-only quantization plans and independent certificate geometries."""
import math
from dataclasses import dataclass
import torch
from lighthead.data.channel_layout.plan import Layout, weight_branch, pad
from lighthead.quantization.base.quant import fit_quant, weight_bytes


def rank(x): return x.argsort(descending=True, stable=True)
def safe(x): return x.clamp_min(1e-12)
def normal_diag(x, pow2=False):
    x=safe(x.double()); x=(x/x.log().mean().exp()).clamp(1/16,16)
    if pow2: x=2**x.log2().round()
    return x.float().double()

def score_table(stats, gamma, wrms, p99, residual=None):
    out=dict(stats); a=gamma.abs().double(); b=safe(wrms.double())
    out.update(norm=a, norm_rms=a*b, norm_p99=a*p99, ratio_weight=a/b,
               norm_rms_half=a*b.sqrt(), rms_norm_half=a.sqrt()*b)
    if residual is not None:
        e=safe(residual.double());out.update(residual_actual=e,norm_residual_actual=a*e,ratio_residual=a/e)
    return out

@dataclass
class Plan:
    perm: torch.Tensor
    diag: torch.Tensor # original coordinate order
    segments: list # (bit, real channels)
    group: int
    align: int
    mode: str
    objective: str
    def branches(self):
        off=0
        for i,(b,k) in enumerate(self.segments):
            if k:
                al=math.lcm(self.group,self.align);p=(k+al-1)//al*al
                yield i,off,off+k,b,p
                off+=k
    @property
    def d(self):return self.perm.numel()
    def bytes(self,n):
        return sum(n*k*2 if b==16 else weight_bytes(n,k,b,self.group,self.mode.startswith('affine') and i==0) for i,_,_,b,k in self.branches())
    def serial(self):return dict(perm=self.perm.cpu(),diag=self.diag.cpu(),segments=self.segments,group=self.group,align=self.align,mode=self.mode,objective=self.objective)
    @classmethod
    def restore(cls,x,device):return cls(x['perm'].to(device),x['diag'].to(device).double(),x['segments'],x['group'],x['align'],x['mode'],x['objective'])


def make_plan(scores,diag,order,select,segments,group,align,mode,objective):
    d=len(diag);assert sum(k for b,k in segments)==d and all(k>=0 and b in (4,5,6,7,8,16) for b,k in segments)
    ids=torch.arange(d,device=diag.device);priority=rank(scores[select].to(diag.device));order_ids=ids if order=='original' else rank(scores[order].to(diag.device))
    # Assign highest ranked channels to highest precision, then independently order each branch.
    owner=torch.empty_like(ids);off=0
    for i in sorted(range(len(segments)),key=lambda i:segments[i][0],reverse=True):
        k=segments[i][1];owner[priority[off:off+k]]=i;off+=k
    perm=torch.cat([order_ids[owner[order_ids]==i] for i in range(len(segments))]);return Plan(perm,diag.double(),segments,group,align,mode,objective)


def reconstructed(w,p,gamma,grid,iters):
    """Return actual decoded weight, FP16 operand envelope, original residual.
    All outputs except branch list are in original coordinates. No input access.
    """
    qorig=torch.empty_like(w,dtype=torch.float64);qe=torch.empty_like(qorig);re=torch.empty_like(qorig);branches=[]
    for i,lo,hi,b,k in p.branches():
        ids=p.perm[lo:hi];d=p.diag[ids];x=pad(w[:,ids].double()*d,k)
        if b==16:q=x.half().double()
        else:
            mode=p.mode if i==0 else 'max';imp=None
            if p.objective=='norm' and i==0:imp=pad((gamma[ids]/d).square()[None],k).flatten();imp=imp/safe(imp.mean())
            q=fit_quant(x,b,p.group,mode,importance=imp,grid=grid,iters=iters)
        qh=q.half().double();q0=q[:,:hi-lo]/d;qh0=qh[:,:hi-lo]/d
        qorig[:,ids]=q0;qe[:,ids]=torch.maximum(q0.abs(),qh0.abs());re[:,ids]=torch.maximum((w[:,ids].double()-q0).abs(),(w[:,ids].double()-qh0).abs())
        branches.append((ids,d,q))
    if not torch.isfinite(re).all():raise ValueError('nonfinite reconstruction')
    return qorig,qe,re,branches


def stats_for_plan(w,p,gamma,batch,grid,iters):
    se=torch.zeros(p.d,device=w.device,dtype=torch.float64);env=torch.zeros_like(se)
    for st in range(0,len(w),batch):
        ww=w[st:st+batch];q,_,e,_=reconstructed(ww,p,gamma,grid,iters);se+=(ww.double()-q).square().sum(0);env+=e.square().sum(0)
    rms=(se/len(w)).sqrt();er=(env/len(w)).sqrt()
    return rms,er,float((gamma.abs()*er).sum())


def fixed_groups(ids,size):return [x for x in ids.split(size) if len(x)]
def variable_groups(ids,size,hot,hot_size):
    # Fixed metadata budget: number of groups equals ceil(K/size).
    d=len(ids);budget=math.ceil(d/size);hot=min(hot,d-1);n_hot=math.ceil(hot/hot_size) if hot else 0
    if n_hot>=budget:raise ValueError('hot group allocation exhausts group budget')
    remain=budget-n_hot
    if d-hot<remain:raise ValueError('not enough channels for groups')
    return fixed_groups(ids[:hot],hot_size)+list(torch.tensor_split(ids[hot:],remain))

@dataclass
class Geometry:
    name: str
    groups: list
    diag: torch.Tensor
    round_mode: str
    def __post_init__(self):
        d=len(self.diag);self.ids=torch.cat(self.groups);self.sizes=[len(g) for g in self.groups]
        if not torch.equal(self.ids.sort().values,torch.arange(d,device=self.ids.device)):raise ValueError('groups must partition original channels')
        self.index=torch.repeat_interleave(torch.arange(len(self.groups),device=self.ids.device),torch.tensor(self.sizes,device=self.ids.device))
    def norms(self,x):
        y=x[:,self.ids].square()
        if len(set(self.sizes))==1:return y.reshape(len(x),len(self.sizes),self.sizes[0]).sum(-1).sqrt()
        z=torch.zeros((len(x),len(self.sizes)),device=x.device,dtype=x.dtype);z.scatter_add_(1,self.index.expand(len(x),-1),y);return z.sqrt()
    def bytes(self,n):return n*4*(len(self.groups)+(len(self.groups) if self.round_mode=='group' else 1)+1)
    def activation(self,h,delta):
        return self.norms(h/self.diag),self.norms(delta/self.diag) if self.round_mode=='group' else delta.norm(dim=1,keepdim=True)
    def radius(self,e,q,hn,dn):
        en=self.norms(e*self.diag);qn=self.norms(q*self.diag) if self.round_mode=='group' else q.norm(dim=1,keepdim=True)
        return hn@en.T+dn@qn.T,en


def geometries(p,gamma,wrms,er,orders,sizes,diags,round_modes,hot,hot_size,variable):
    dev=p.perm.device;ids=torch.arange(p.d,device=dev);a=safe(gamma.abs());b=safe(er);w=safe(wrms)
    scores={'norm':a,'rms':w,'residual':b,'product':a*b,'ratio':a/b,'weight_ratio':a/w,'weight_product':a*w,'activation_ratio':a/p.diag}
    dtab={'none':torch.ones_like(a),'quant':p.diag,'norm':normal_diag(a.sqrt()),'norm_pow2':normal_diag(a.sqrt(),True),'balance':normal_diag((a/b).sqrt()),'balance_pow2':normal_diag((a/b).sqrt(),True),'weight':normal_diag((a/w).sqrt())}
    # Baseline: same quantization groups, diagonal and per-group rounding as lighthead.data.channel_layout.
    qgroups=[]
    for _,lo,hi,_,_ in p.branches():qgroups+=fixed_groups(p.perm[lo:hi],p.group)
    yield Geometry('baseline',qgroups,p.diag,'group')
    for o in orders:
        order=ids if o=='original' else p.perm if o=='quant' else rank(scores[o]);
        for s in sizes:
            sets=[('b'+str(s),fixed_groups(order,s))]
            if variable and o not in ('original','quant'):
                if math.ceil(min(hot,p.d-1)/hot_size)<math.ceil(p.d/s):sets.append((f'v{s}h{hot}s{hot_size}',variable_groups(order,s,hot,hot_size)))
            for tag,groups in sets:
                for dg in diags:
                    for rm in round_modes:yield Geometry(f'{o}_{tag}_{dg}_{rm}',groups,dtab[dg],rm)


def transformed_input(h,p):
    original=h.clone();hd=original.double();delta=torch.empty_like(hd);used=[]
    for _,lo,hi,_,k in p.branches():
        ids=p.perm[lo:hi];d=p.diag[ids];exact=hd[:,ids]/d;u=pad(exact,k).half().double();delta[:,ids]=(exact-u[:,:hi-lo])*d;used.append(u)
    if not torch.isfinite(delta).all():raise ValueError('nonfinite transformed input')
    return original,delta,used
