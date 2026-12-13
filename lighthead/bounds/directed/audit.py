"""Outside timed path: every stage against native; optional independent FP64 diagnostic."""
import torch
from .mathbound import gamma_up
from lighthead.native.qualification_tools.dispatch import bits_bad

def audit_stages(st,ref,k):
    target=ref.float();threshold=ref.topk(k,dim=1).values[:,-1:].float();req=target>=threshold
    out={};previous=None
    for j,(lo,hi,counts) in enumerate(st['stages']):
        out[f'stage{j}_bound_bad']=int(((target<lo)|(target>hi)|~torch.isfinite(lo)|~torch.isfinite(hi)|(lo>hi)).sum().item())
        out[f'stage{j}_missing']=int((req&~((hi>=st['threshold'][:,None])|st['seed_mask'])).sum().item())
        out[f'stage{j}_count_sum']=int(counts.sum().item())
        out[f'stage{j}_monotone_bad']=0 if previous is None else int(((lo<previous[0])|(hi>previous[1])).sum().item())+int((counts>previous[2]).sum().item())
        previous=(lo,hi,counts)
    return out

def fp64_audit(x,w,ref,st,chunk=4096):
    # Separate FP64 GEMM diagnostic, not a proof of the opaque BLAS internals.
    # All FP16 products are exactly representable in FP64. The gamma64 term
    # encloses normal RN reduction under the stated model; magnitude bound via
    # positive dot products (also corrected). Use outer nextafter for operations.
    xd=x.double();m,d=x.shape;g=gamma_up(2*d+2,53);g32=gamma_up(2*d+2)
    oracle_bad=0;native_model_bad=0;ambiguous=0
    inf=lambda a:torch.full_like(a,float('inf'))
    up=lambda a:torch.nextafter(a,inf(a));down=lambda a:torch.nextafter(a,-inf(a))
    for p in range(0,len(w),chunk):
        ww=w[p:p+chunk].double();z=xd@ww.T;absdot=xd.abs()@ww.abs().T
        # gamma < 1/2, 1+2gamma >= 1/(1-gamma); no empirical constant.
        mag=up(absdot*up(torch.full_like(absdot,1+2*g)))
        e=up(mag*g);real_lo=down(z-e);real_hi=up(z+e)
        ol=real_lo.half().float();oh=real_hi.half().float();ambiguous+=int((ol!=oh).sum().item())
        ll=st['lower'][:,p:p+len(ww)];uu=st['upper'][:,p:p+len(ww)]
        # Require intersection with ideal rounded real value interval, not that
        # a noisy FP64 point estimate is exact at a rounding midpoint.
        oracle_bad+=int(((oh<ll)|(ol>uu)).sum().item())
        stock_e=up(mag*g32);nl=down(real_lo-stock_e).half().float();nu=up(real_hi+stock_e).half().float();v=ref[:,p:p+len(ww)].float()
        native_model_bad+=int(((v<nl)|(v>nu)|~torch.isfinite(z)).sum().item())
    return dict(fp64_oracle_bad=oracle_bad,fp64_native_model_bad=native_model_bad,fp64_round_ambiguous=ambiguous)


def audit_list(st):
    m,n=st['mask'].shape;bad=0
    for i in range(m):
        ct=int(st['terminal'][i].item());seed=st['seed'][i];ids=st['terminal_lists'][i]
        if not 0<=ct<=n:bad+=1;continue
        z=torch.cat((seed,ids[:ct].long()))
        if bool(((z<0)|(z>=n)).any()):bad+=1;continue
        rebuilt=torch.zeros(n,dtype=torch.bool,device=z.device);rebuilt.scatter_(0,z,True)
        bad+=int((rebuilt!=st['mask'][i]).sum().item())+int(z.numel()!=int(rebuilt.sum().item()))
    return bad
