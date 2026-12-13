"""Diagnostic only: alternative initial-stage bounds using actual fused residual coarse output.
No production kernel changes, no Holder fallback decisions or latency claims.
"""
import statistics
import torch
from lighthead.data.geometry_io.bounds import gamma
from lighthead.bounds.geometry.core import Geometry
from lighthead.kernels.native_layers.core import up32
from lighthead.bounds.holder.holder import lp_diag,norms
from lighthead.core.residual_base.spec import q

P_VALUES=(1.5,1.7)

class HolderTables:
    def __init__(self,ngamma,er,geo,n,residual_norms=None):
        self.plans=[]
        # The stock L2 bound is recorded separately by diagnose().
        powers = P_VALUES if residual_norms is None else tuple(
            q / (q - 1) for q in dict.fromkeys(residual_norms) if q != 2
        )
        for p in powers:
            d=lp_diag(ngamma,er,p);g=Geometry('screen',geo.groups,d,'global')
            self.plans.append((p,g,torch.empty((n,len(g.groups)),device=d.device,dtype=torch.float32)))
    def add(self,st,env):
        for p,g,table in self.plans:
            table[st:st+len(env)]=up32(norms(env*g.diag,g,p/(p-1))*(1+1e-12))
    def bytes(self):return sum(t.numel()*t.element_size() for _,_,t in self.plans)


def diagnose(head,x,ref,seed,t,k):
    # Recompute actual initial coarse GEMV only. Threshold is from real seed
    # rescore on the same input; all alternatives use same threshold and center.
    _,center,err,an,upper,lower=head.initial_fused(x)
    center=center.flatten().double();err=err.flatten().double();ref=ref.flatten();t=t.reshape(())
    seedmask=torch.zeros_like(ref,dtype=torch.bool);seedmask[seed]=True
    truth=(ref>=ref.topk(k).values[-1])&~seedmask
    stock=gamma(head.d+2)*x.double().norm()*head.wn.double()
    terms=[an.double()[None,:]*head.r0.double()]
    alt={}
    def interval(rad):
        total=(err+rad+stock)*1.001+1e-5*(1+center.abs())
        return (center-total).half().float(),(center+total).half().float()
    def record(tag,lo,hi,table_count):
        live=((hi>=t)|~torch.isfinite(hi))&~seedmask
        return dict(bound=tag,candidates=int(live.sum()),missing_topk=int((truth&~live).sum()),interval_violations=int(((lo>ref)|(hi<ref)).sum()),nonfinite=int((~torch.isfinite(lo)|~torch.isfinite(hi)|(lo>hi)).sum()),tables=table_count)
    out=[record('l2_actual',lower.flatten(),upper.flatten(),1)]
    for p,g,table in head.holder_tables.plans:
        a=norms(x.double()/g.diag,g,p).flatten()
        z=a[None,:]*table.double();terms.append(z)
        lo,hi=interval(z.sum(-1));alt[p]=(lo,hi)
        out.append(record(f'holder{p:g}',lo,hi,1))
        out.append(record(f'min_l2_holder{p:g}',torch.maximum(lo,lower.flatten()),torch.minimum(hi,upper.flatten()),2))
    lo,hi=interval(torch.stack(terms).amin(0).sum(-1))
    out.append(record('group_min_all',torch.maximum(lo,lower.flatten()),torch.minimum(hi,upper.flatten()),len(terms)))
    return out


def summarize(rows):
    groups={}
    for r in rows:groups.setdefault((r['method'],r['bound']),[]).append(r)
    ans=[]
    for (method,bound),rs in groups.items():
        v=[r['candidates'] for r in rs]
        bad={key:sum(r[key] for r in rs) for key in ('missing_topk','interval_violations','nonfinite')}
        ans.append(dict(method=method,bound=bound,inputs=len(rs),initial_rows_mean=statistics.mean(v),initial_rows_p50=q(v,.5),initial_rows_p95=q(v,.95),initial_rows_max=max(v),tables=rs[0]['tables'],**bad,diagnostic_pass=not any(bad.values())))
    return ans
