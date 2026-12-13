"""Offline joint scale search. No runtime format changes, no capture used.
All candidates are evaluated in FP64 with the exact stored FP16 scales.
"""
import torch
from lighthead.quantization.objectives.quant import Objective as LegacyObjective, fit_base, fit_residual
from lighthead.kernels.native_layers.core import pack, unpack, fit_plane

EXTRA={'norm25':2.5,'norm35':3.5,'norm4':4.,'norm5':5.}
class Objective(LegacyObjective):
    def __init__(self,gamma,g,name,sigma=None):
        super().__init__(gamma,g,'norm2' if name in EXTRA else name,sigma)
        if name in EXTRA:self.name=name;self.p=EXTRA[name]
JOINT={'jbalanced':(False,False),'jlate':(True,False),'jguard':(True,True)}

def joint_fit(w,bits,g,obj,signed,planes,gamma,robj,grid,iters,mode,power=2.,passes=1):
    """Returns base (q,s,c), packed residual tuples, and group-level proxy stats.
    Compare stage norms relative to the original greedy stage norms, with a
    floor of 1e-4 times stage0 norm. Baseline is always a feasible candidate.
    The floor affects offline ranking only, never the runtime certificate.
    """
    if mode not in JOINT or not planes or any(b not in (1,2) for b in planes) or passes<1 or not 1<=power<=5:raise ValueError('joint config')
    n,d=w.shape;x=w.double().reshape(n,-1,g)
    weights=gamma.double().abs().reshape(1,-1,g)
    weights=torch.where(weights.amax(-1,keepdim=True)>0,weights,torch.ones_like(weights))
    weights=weights/weights.amax(-1,keepdim=True)
    qm=(1<<(bits-1))-1;mn=-qm-int(signed)
    q,s,c=fit_base(w,bits,g,obj,signed,grid,iters)
    ss=[s.double()];cc=[c.reshape_as(x)]
    r=w.double()-q
    for b in planes:
        packed,scale,v=fit_residual(r,g,b,gamma,robj,grid,iters)
        ss.append(scale.double());cc.append((2*unpack(packed,b)-((1<<b)-1)).reshape_as(x).int());r=r-v
    def norms(sc,co):
        base=co[0]*sc[0][...,None];r=x-base;rh=x-base.half().double();out=[]
        for j in range(len(sc)):
            if j:
                v=co[j]*sc[j][...,None];r=r-v;rh=rh-v
            env=torch.maximum(r.abs(),rh.abs())*weights
            out.append(torch.linalg.vector_norm(env,ord=power,dim=-1))
        return torch.stack(out,dim=-1)
    base_norm=norms(ss,cc);den=base_norm.clamp_min(base_norm[...,:1]*1e-4).clamp_min(1e-20)
    late,guard=JOINT[mode];alpha=torch.tensor([1.,1.,2.,4.][:len(ss)] if late else [1.]*len(ss),device=w.device,dtype=torch.float64)
    def score(z):return ((z/den)*alpha).sum(-1)/alpha.sum()
    best_s=ss;best_c=cc;best_norm=base_norm;best_loss=score(base_norm)
    # Refit suffix greedily for each changed coordinate. This is a proposal,
    # not the objective: accept only if the full multi-stage score decreases.
    def trial(j,scale):
        sc=best_s[:j];co=best_c[:j];r=x.clone()
        for s,c in zip(sc,co):r=r-c*s[...,None]
        for k in range(j,len(best_s)):
            if k==j:
                s=scale.clamp(2**-24,65504).half().double()
                if k==0:c=(r/s[...,None]).round().clamp(mn,qm).int()
                else:
                    m=(1<<planes[k-1])-1;c=(2*((r/s[...,None]+m)/2).round().clamp(0,m)-m).int()
            else:
                b=planes[k-1];packed,s,v=fit_plane(r.reshape(n,d),g,b,gamma);s=s.double();c=(2*unpack(packed,b)-((1<<b)-1)).reshape_as(x).int()
            sc.append(s);co.append(c);r=r-c*s[...,None]
        z=norms(sc,co);loss=score(z);take=loss<best_loss
        if guard:take=take & (z[...,0]<=base_norm[...,0])
        return sc,co,z,loss,take
    for _ in range(passes):
        for j in range(len(ss)):
            origin=best_s[j]
            for f in (.90,.96,1.04,1.10):
                sc,co,z,loss,take=trial(j,origin*f)
                best_s=[torch.where(take,u,v) for u,v in zip(sc,best_s)]
                best_c=[torch.where(take[...,None],u,v) for u,v in zip(co,best_c)]
                best_norm=torch.where(take[...,None],z,best_norm);best_loss=torch.where(take,loss,best_loss)
    q=(best_c[0]*best_s[0][...,None]).reshape_as(w)
    residual=[]
    for b,s,c in zip(planes,best_s[1:],best_c[1:]):
        residual.append((pack(((c+((1<<b)-1))//2).reshape_as(w),b),s.half()))
    # Summable statistics (avoid averaging batch averages).
    stats={'joint_groups':best_loss.numel(),'joint_score_before_sum':float(score(base_norm).sum()),'joint_score_after_sum':float(best_loss.sum()),'joint_improved_groups':int((best_loss<score(base_norm)).sum())}
    for j in range(len(ss)):
        stats[f'joint_stage{j}_before_sum']=float(base_norm[...,j].sum());stats[f'joint_stage{j}_after_sum']=float(best_norm[...,j].sum())
    return (q,best_s[0].half(),best_c[0].reshape_as(w)),residual,stats
