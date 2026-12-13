"""Build channel statistics exclusively from checkpoint weights, no capture."""
import argparse
from pathlib import Path
import torch
from lighthead.data.weights.prepare import load_model
from lighthead.data.norm_weights.basis import load_tensor,scale_vector,floats,names
from lighthead.data.geometry_io.experiment import csvwrite
from .plan import channel_stats

def build(w,meta,norm,alphas,types,group,batch,seed):
    diags={'original':torch.ones(w.shape[1],dtype=torch.float32)}
    for a in alphas:
        if a==0:continue
        for t in types:diags[f'norm_a{a:g}_{t}']=scale_vector(norm,a,t=='pow2').float().cpu()
    stats={}
    for name,d in diags.items():
        stats[name]=channel_stats(w,norm,d,group,batch,seed);print('rankings',name,flush=True)
    return dict(version=1,data_free=True,meta=meta,group=group,seed=seed,diags=diags,stats=stats)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--alphas',type=floats,default=[.5]);p.add_argument('--diag-types',type=names,default=['real','pow2']);p.add_argument('--group',type=int,default=128);p.add_argument('--batch',type=int,default=1024);p.add_argument('--seed',type=int,default=42);p.add_argument('--device',default='cuda');a=p.parse_args()
    if a.out.exists() or a.batch<1 or not set(a.diag_types)<={'real','pow2'}:p.error('bad settings/output exists')
    with torch.inference_mode():
        w,m=load_model(a.model,a.device);norm=load_tensor(a.model,'model.norm.weight').flatten();asset=build(w[:m['vocab']],m,norm,a.alphas,a.diag_types,a.group,a.batch,a.seed)
        a.out.parent.mkdir(parents=True,exist_ok=True);tmp=a.out.with_suffix(a.out.suffix+'.tmp');torch.save(asset,tmp);tmp.replace(a.out)
        rows=[]
        for domain,ss in asset['stats'].items():
            for j in range(m['k']):rows.append(dict(domain=domain,channel=j,diag=float(asset['diags'][domain][j]),**{k:float(v[j]) for k,v in ss.items()}))
        csvwrite(a.out.with_suffix('.channels.csv'),rows)
        concentration=[]
        for domain,ss in asset['stats'].items():
            for metric in ('residual','norm_residual','max_frequency','scale_damage','loo','norm_loo'):
                v=ss[metric].square() if metric in ('residual','norm_residual') else ss[metric].clamp_min(0)
                v=v.sort(descending=True).values;total=float(v.sum())
                for k in (1,8,16,32,64,128,256,512,1024,2048):
                    if k<=len(v):concentration.append(dict(domain=domain,metric=metric,channels=k,positive_total=total,fraction=float(v[:k].sum())/max(total,1e-100)))
        csvwrite(a.out.with_suffix('.concentration.csv'),concentration)
        print('saved',a.out,flush=True)
if __name__=='__main__':main()
