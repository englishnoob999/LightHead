import json

from pathlib import Path

import torch

import torch.nn.functional as F

DEFAULT_SHAPES='32,64,128,256,384,512,768,1024,1536,2048,3072,4096'



def parse_rows(s):
    if str(s).lower()=='auto':return 'auto'
    rows=[int(x) for x in str(s).split(',')]
    if not rows or min(rows)<0:raise ValueError('invalid row list')
    return rows



def add_args(p):
    p.add_argument('--auto-shapes',default=DEFAULT_SHAPES)
    p.add_argument('--auto-final-min',type=int,default=512,help='minimum final rescore capacity for automatic selection')
    p.add_argument('--auto-probes',type=int,default=8,help='synthetic M1 inputs; no captures used')



def shape_options(a,n,seed_counts,need_final):
    seed_min=min(seed_counts+[a.auto_final_min]) if need_final else min(seed_counts)
    if min(seed_counts)<1 or max(seed_counts)>n:raise ValueError('invalid seed counts')
    if a.auto_probes<1 or a.auto_final_min<1:raise ValueError('positive auto-probes/final-min required')
    r=parse_rows(a.auto_shapes)
    if r=='auto' or min(r)<1:raise ValueError('explicit positive auto-shapes required')
    return sorted(set(x for x in r+list(seed_counts)+([a.auto_final_min] if need_final else []) if seed_min<=x<=n))



def choose(records,minimum,maximum):
    eligible=[r['rows'] for r in records if minimum<=r['rows']<=maximum and r['kernel_match'] and r['bit_mismatch']==0 and r['tested_values']>0]
    if not eligible:raise RuntimeError(f'No qualified Native Linear shape in [{minimum},{maximum}]; inspect dispatch.json; refusing fast path')
    return min(eligible)



def signature(fn,device):
    # Only CUDA events; exact ordered names, not a substring or variant number.
    for _ in range(2):fn()
    torch.cuda.synchronize(device)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as p:
        fn();torch.cuda.synchronize(device)
    names=[e.name for e in p.events() if e.device_type==torch.autograd.DeviceType.CUDA]
    if not names:raise RuntimeError('CUDA profiler returned no events (CUPTI unavailable?)')
    return names



def synthetic_x(k,probes,device):
    g=torch.Generator(device='cpu').manual_seed(90117)
    for i in range(probes):
        x=torch.randn((1,k),generator=g,dtype=torch.float32)
        x*= (1.,.125,4.,.5)[i%4]
        if i%4==3:x[:,::2]*=8
        yield x.to(device=device,dtype=torch.float16)



def bits_bad(a,b):
    if a.dtype not in (torch.float16,torch.bfloat16) or b.dtype!=a.dtype or a.shape!=b.shape:raise ValueError('unexpected 16-bit probe output')
    return int((a.view(torch.int16)!=b.view(torch.int16)).sum().item())



@torch.inference_mode()
def qualify(a,w,seed_counts,auto_seed,auto_final,path,stock_fn=None):
    """Real weight, synthetic inputs only. Profile the actual live stock callable if supplied."""
    path=Path(path);n,k=w.shape;device=w.device
    if not w.is_cuda or w.dtype!=torch.float16 or not w.is_contiguous():raise ValueError('auto dispatch requires contiguous CUDA FP16 weights')
    if torch.cuda.is_current_stream_capturing():raise RuntimeError('dispatch qualification must run outside CUDA graph capture')
    stock_fn=stock_fn or (lambda x:F.linear(x,w))
    minimum=min(seed_counts);shapes=shape_options(a,n,seed_counts,auto_final)
    report=dict(complete=False,n=n,k=k,dtype=str(w.dtype),stride=list(w.stride()),gpu=torch.cuda.get_device_name(device),capability=list(torch.cuda.get_device_capability(device)),torch=str(torch.__version__),cuda=torch.version.cuda,allow_tf32=torch.backends.cuda.matmul.allow_tf32,allow_fp16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,allow_fp16_accumulation=getattr(torch.backends.cuda.matmul,'allow_fp16_accumulation',None),probes=a.auto_probes,requested_seed_counts=seed_counts,requested_final_min=a.auto_final_min,final_cap=a.final_cap,stock_source='live _apply_head' if getattr(a,'live_dispatch',False) else 'local M1 F.linear',records=[],note='Eager CUDA kernel identity and synthetic bit checks are empirical qualification, not all-input proof. No evaluation hidden states used. No persistent cache.')
    def save():path.write_text(json.dumps(report,indent=2,ensure_ascii=False))
    save()
    try:
        if not shapes:raise ValueError('no legal probe shapes')
        xs=list(synthetic_x(k,a.auto_probes,device));x=xs[0]
        # Select deterministic random distinct rows; compare all actual active rows,
        # including arbitrary row positions, rather than just high logits.
        g=torch.Generator(device='cpu').manual_seed(90118)
        ids=torch.randperm(n,generator=g)[:max(shapes)].to(device)
        refs=[]
        for z in xs:
            full=stock_fn(z)
            if full.shape!=(1,n) or full.dtype!=torch.float16:raise RuntimeError('unexpected stock probe shape/dtype')
            refs.append(full.flatten().index_select(0,ids))
            del full
        if any(r.dtype!=torch.float16 or not bool(torch.isfinite(r).all()) for r in refs):raise RuntimeError('invalid stock probe output')
        ref_sig=signature(lambda:stock_fn(x),device);report['stock_kernels']=ref_sig;save()
        for rows in shapes:
            ww=w.index_select(0,ids[:rows]);sig=signature(lambda:F.linear(x,ww),device);match=sig==ref_sig;bad=values=0
            # Full active shape and partially active zero/row0 padding. All comparisons
            # use the same weight IDs and input values as the stock reference.
            for active in sorted(set([rows,min(rows,1),min(rows,minimum),min(rows,max(seed_counts)),min(rows,rows//2 or 1)])):
                for pad in ('zero','row0') if active<rows else ('none',):
                    if active==rows:packed=ww
                    elif pad=='zero':packed=F.pad(ww[:active],(0,0,0,rows-active))
                    else:packed=torch.cat((ww[:active],w[:1].expand(rows-active,-1)),dim=0)
                    for z,ref in zip(xs,refs):
                        v=F.linear(z,packed).flatten()[:active];bad+=bits_bad(v,ref[:active]);values+=active
                    del packed
            report['records'].append(dict(rows=rows,kernel_match=match,bit_mismatch=bad,tested_values=values,kernels=sig));save();print(f'[native qualification] rows={rows} kernel_match={match} bit_mismatch={bad}/{values}',flush=True);del ww
        if auto_seed:report['seed_rows']={str(c):choose(report['records'],c,n) for c in seed_counts}
        if auto_final:report['native_rows']=choose(report['records'],a.auto_final_min,min(n,a.final_cap))
        report['complete']=True;save();return report
    except Exception as e:
        report['error']=str(e);save();raise


