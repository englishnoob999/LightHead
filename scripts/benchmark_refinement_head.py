#!/usr/bin/env python3
"""CUDA-graph candidate-pipeline microbenchmark (real weights, optional captured hidden states).
Includes Humming, seed FP16 GEMM and screening/refinement; excludes final native
rescore and sampler. Seed uses F.linear, not production-qualified Lt descriptors.
Use benchmark_refinement.py for production end-to-end comparison.
"""
import argparse
import csv
import gc
from pathlib import Path
import statistics
from types import SimpleNamespace

def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--model',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--batch-sizes',type=int,nargs='+',default=[1,2,4,8,16,32,64])
    p.add_argument('--high-bits',type=int,nargs='+',choices=range(3,8),default=[5,6])
    p.add_argument('--modes',nargs='+',choices=['split','fused','persistent'],default=['split','fused','persistent'])
    p.add_argument('--tiles',type=int,nargs='+',choices=[16,32,64,128],default=[32])
    p.add_argument('--samples',type=int,default=8);p.add_argument('--iters',type=int,default=200)
    p.add_argument('--seed',type=int,default=12345);p.add_argument('--seed-count',type=int,default=32)
    p.add_argument('--sample-k',type=int,default=20);p.add_argument('--ctas',type=int,default=512)
    p.add_argument('--hidden-states',type=Path,help='Optional torch-saved FP16 tensor [rows, hidden]; otherwise synthetic RMSNorm-scaled Gaussian')
    p.add_argument('--assume-rn',action='store_true',required=True)
    a=p.parse_args()
    bs=sorted(set(a.batch_sizes))
    if not 1<=min(bs)<=max(bs)<=64 or not 1<=a.sample_k<=a.seed_count<=256 or max(bs)*a.seed_count>2048 or min(a.iters,a.samples,a.ctas)<=0:
        p.error('invalid microbench geometry')
    if a.out.exists():p.error('output already exists')
    import torch
    import torch.nn.functional as F
    from lighthead.integration.vllm.contract import resolve_evaluation_model
    from lighthead.data.weights.prepare import load_model
    from lighthead.data.norm_weights.basis import load_tensor
    from lighthead.data.checkpoint_tools.capture import digest
    from lighthead.integration.public_runtime import asset_for
    from lighthead.native.lt_backend.head import NativeRescoreHead
    from lighthead.native.lt_backend.native import capture
    from lighthead.bounds.directed.audit import audit_list
    from lighthead.core.metadata.split_variant import variant_name
    from os import environ
    if torch.cuda.device_count()!=1:raise RuntimeError('expose one CUDA GPU')
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    if hasattr(torch.backends.cuda.matmul,'allow_fp16_accumulation'):
        torch.backends.cuda.matmul.allow_fp16_accumulation=False
    torch.backends.cuda.matmul.allow_tf32=False
    with torch.inference_mode():
        path,_=resolve_evaluation_model(a.model);path=Path(path)
        w,meta=load_model(path);w=w[:meta['vocab']].contiguous()
        n,d=w.shape;device=w.device
        if a.seed_count>n:raise ValueError('seed count exceeds vocabulary')
        norm=load_tensor(path,'model.norm.weight').flatten()
        cache=Path(environ.get('LIGHTHEAD_CACHE_DIR',str(Path.home()/'.cache'/'lighthead')))/'assets'
        _,asset=asset_for(w,norm,digest(w),cache)
        rows_needed=a.samples*max(bs)
        if a.hidden_states:
            bank=torch.load(a.hidden_states,map_location='cpu',weights_only=True)
            if not isinstance(bank,torch.Tensor) or bank.ndim!=2 or bank.shape[1]!=d or len(bank)<rows_needed:
                raise ValueError(f'hidden states must be tensor with at least {rows_needed} rows of D={d}')
            bank=bank[:rows_needed].to(device=device,dtype=w.dtype).contiguous()
            source='captured'
        else:
            rng=torch.Generator(device='cpu').manual_seed(a.seed)
            bank=torch.randn(rows_needed,d,generator=rng)
            bank=bank/bank.square().mean(dim=1,keepdim=True).sqrt()
            bank=(bank*norm.float().cpu()).to(device=device,dtype=w.dtype).contiguous()
            source='synthetic'
        if not bool(torch.isfinite(bank).all()):raise ValueError('nonfinite hidden states')
        a.out.parent.mkdir(parents=True,exist_ok=True)
        records=[];base={}
        def save():
            with a.out.open('w',newline='') as f:
                wr=csv.DictWriter(f,fieldnames=list(records[0]));wr.writeheader();wr.writerows(records)
        groups=[(None,[('progressive_int5',None,32)])]
        for b in sorted(set(a.high_bits)):
            modes=[(variant_name(b,mode,tile),mode,tile) for mode in dict.fromkeys(a.modes)
                   for tile in ([32] if mode=='split' else sorted(set(a.tiles)))]
            groups.append((b,modes))
        for bits,modes in groups:
            # Reuse the exact same quantized payload when comparing launch
            # strategies, not merely a fresh quantization with the same bits.
            head=NativeRescoreHead(w,asset,'progressive_int5' if bits is None else variant_name(bits),ctas=a.ctas)
            head.sample_k=a.sample_k
            for m in bs:head.bind_native(SimpleNamespace(m=m,linear=F.linear))
            for variant,mode,tile in modes:
                if bits is not None:head.split_mode=mode;head.split_tile=tile
                for m in bs:
                    x=bank[:m].clone()
                    def run():return head.candidates(x,m*a.seed_count,a.seed_count)
                    graph,state=capture(run,device)
                    us=[];initial=[];terminal=[];bad=missing=bound_bad=list_bad=0
                    for sample in range(a.samples):
                        x.copy_(bank[sample*max(bs):sample*max(bs)+m])
                        graph.replay()
                        ref=F.linear(x,w)
                        target=ref>=ref.topk(a.sample_k,dim=1).values[:,-1:]
                        bad+=int(not bool(state['ok'].item()))
                        missing+=int((target&~state['mask']).sum().item())
                        lo=state['lower'];hi=state['upper'];rf=ref.float()
                        bound_bad+=int(((rf<lo)|(rf>hi)|~torch.isfinite(lo)|~torch.isfinite(hi)|(lo>hi)).sum().item())
                        list_bad+=audit_list(state)
                        initial.extend(state['initial'].tolist());terminal.extend(state['terminal'].tolist())
                        # Same sample held fixed during event measurement. All
                        # audit/snapshot copies and input updates are outside.
                        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                        start.record()
                        for _ in range(a.iters):graph.replay()
                        end.record();end.synchronize()
                        us.append(start.elapsed_time(end)*1000/a.iters)
                    mean=statistics.mean(us)
                    if variant=='progressive_int5':base[m]=mean
                    row=dict(variant=variant,m=m,input_source=source,samples=a.samples,iters=a.iters,
                        mean_candidate_graph_us=mean,median_candidate_graph_us=statistics.median(us),
                        speedup_vs_progressive=base[m]/mean,mean_initial_nonseed=statistics.mean(initial),
                        mean_final_nonseed=statistics.mean(terminal),max_final_nonseed=max(terminal),
                        bad_batches=bad,missing_topk=missing,bound_bad=bound_bad,list_bad=list_bad)
                    records.append(row);save();print(row,flush=True)
                    del graph,state,x,ref,target,lo,hi,rf,run
                gc.collect();torch.cuda.empty_cache()
            del head;gc.collect();torch.cuda.empty_cache()
        return 2 if any(r['bad_batches'] or r['missing_topk'] or r['bound_bad'] or r['list_bad'] for r in records) else 0

if __name__=='__main__':raise SystemExit(main())
