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
    p.add_argument('--high-bits',type=int,nargs='+',choices=range(3,9),default=[5,6,7,8],help='8 = direct INT8')
    p.add_argument('--modes',nargs='+',choices=['split','fused','persistent'],default=['split'])
    p.add_argument('--tiles',type=int,nargs='+',choices=[16,32,64,128],default=[32])
    p.add_argument('--samples',type=int,default=8);p.add_argument('--iters',type=int,default=200)
    p.add_argument('--seed',type=int,default=12345);p.add_argument('--seed-count',type=int,default=32)
    p.add_argument('--sample-k',type=int,default=20);p.add_argument('--ctas',type=int,default=512)
    p.add_argument('--hidden-states',type=Path,help='FP16 tensor [rows, hidden] or capture directory with rank banks; otherwise synthetic Gaussian')
    p.add_argument('--shards',type=int,choices=[1,2],default=1,help='Process aligned vocab shards sequentially on one GPU; not TP E2E timing')
    p.add_argument('--counts-only',action='store_true',help='Untimed per-stage candidate counts; writes summary and .rows.csv')
    p.add_argument('--assume-rn',action='store_true',required=True)
    a=p.parse_args()
    bs=sorted(set(a.batch_sizes))
    if not 1<=min(bs)<=max(bs)<=64 or not 1<=a.sample_k<=a.seed_count<=256 or max(bs)*a.seed_count>2048 or min(a.iters,a.samples,a.ctas)<=0:
        p.error('invalid microbench geometry')
    raw_out=a.out.with_suffix('.rows.csv')
    if a.out.exists() or (a.counts_only and raw_out.exists()):p.error('output already exists')
    import torch
    import torch.nn.functional as F
    from lighthead.integration.vllm.contract import resolve_evaluation_model
    from lighthead.data.weights.prepare import load_model
    from lighthead.data.norm_weights.basis import load_tensor
    from lighthead.data.checkpoint_tools.capture import digest
    from lighthead.integration.public_runtime import asset_for
    from lighthead.native.lt_backend.native import capture
    from lighthead.bounds.directed.audit import audit_list,audit_stages
    from lighthead.integration.vllm.shard import build_shard_head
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
        if n%a.shards or n//a.shards<a.seed_count:raise ValueError('invalid shard/seed geometry')
        norm=load_tensor(path,'model.norm.weight').flatten()
        cache=Path(environ.get('LIGHTHEAD_CACHE_DIR',str(Path.home()/'.cache'/'lighthead')))/'assets'
        rows_needed=a.samples*max(bs)
        def load_bank(file):
            bank=torch.load(file,map_location='cpu',weights_only=True)
            if not isinstance(bank,torch.Tensor) or bank.ndim!=2 or bank.shape[1]!=d or len(bank)<rows_needed or bank.dtype!=torch.float16:
                raise ValueError(f'hidden states must be FP16 tensor with at least {rows_needed} rows of D={d}')
            bank=bank[:rows_needed].to(device=device).contiguous()
            if not bool(torch.isfinite(bank).all()):raise ValueError('nonfinite hidden states')
            return bank
        rank_files=None
        if a.hidden_states:
            if a.hidden_states.is_dir():
                import json
                manifest=json.loads((a.hidden_states/'manifest.json').read_text())
                if not manifest.get('complete') or manifest.get('tp')!=a.shards or Path(manifest['model']).resolve()!=path.resolve():
                    raise ValueError('capture directory model or TP/shard count differs')
                rank_files=[a.hidden_states/f'rank{r}.pt' for r in range(a.shards)]
                source='captured_rank'
                bank=None
            else:
                bank=load_bank(a.hidden_states);source='captured'
        else:
            rng=torch.Generator(device='cpu').manual_seed(a.seed)
            bank=torch.randn(rows_needed,d,generator=rng)
            bank=bank/bank.square().mean(dim=1,keepdim=True).sqrt()
            bank=(bank*norm.float().cpu()).to(device=device,dtype=w.dtype).contiguous()
            source='synthetic'
            if not bool(torch.isfinite(bank).all()):raise ValueError('nonfinite hidden states')
        a.out.parent.mkdir(parents=True,exist_ok=True)
        records=[];base={};raw=[]
        def save():
            with a.out.open('w',newline='') as f:
                wr=csv.DictWriter(f,fieldnames=list(records[0]));wr.writeheader();wr.writerows(records)
            if a.counts_only:
                with raw_out.open('w',newline='') as f:
                    wr=csv.DictWriter(f,fieldnames=list(raw[0]));wr.writeheader();wr.writerows(raw)
        groups=[(None,[('progressive_int5',None,32)])]
        for b in sorted(set(a.high_bits)):
            if b==8:
                groups.append((b,[(variant_name(b),'split',32)]))
                continue
            modes=[(variant_name(b,mode,tile),mode,tile) for mode in dict.fromkeys(a.modes)
                   for tile in ([32] if mode=='split' else sorted(set(a.tiles)))]
            groups.append((b,modes))
        import math
        for rank in range(a.shards):
            if rank_files is not None:bank=load_bank(rank_files[rank])
            local_n=n//a.shards;local_w=w[rank*local_n:(rank+1)*local_n].contiguous()
            _,asset=asset_for(local_w,norm,digest(local_w),cache)
            for bits,modes in groups:
                # Same packed weights across launch modes per bit split.
                head,_=build_shard_head(local_w,asset,'progressive_int5' if bits is None else variant_name(bits),ctas=a.ctas)
                head.sample_k=a.sample_k
                for m in bs:head.bind_native(SimpleNamespace(m=m,linear=F.linear))
                for variant,mode,tile in modes:
                    if bits is not None:head.split_mode=mode;head.split_tile=tile
                    for m in bs:
                        x=bank[:m].clone()
                        def run():return head.candidates(x,m*a.seed_count,a.seed_count,snapshots=a.counts_only)
                        if not a.counts_only:graph,state=capture(run,device)
                        us=[];initial=[];terminal=[];bad=missing=bound_bad=list_bad=stage_bad=0
                        detail={}
                        for sample in range(a.samples):
                            x.copy_(bank[sample*max(bs):sample*max(bs)+m])
                            if a.counts_only:state=run()
                            else:graph.replay()
                            ref=F.linear(x,local_w)
                            target=ref>=ref.topk(a.sample_k,dim=1).values[:,-1:]
                            bad+=int(not bool(state['ok'].item()))
                            missing+=int((target&~state['mask']).sum().item())
                            lo=state['lower'];hi=state['upper'];rf=ref.float()
                            bound_bad+=int(((rf<lo)|(rf>hi)|~torch.isfinite(lo)|~torch.isfinite(hi)|(lo>hi)).sum().item())
                            list_bad+=audit_list(state)
                            initial.extend(state['initial'].tolist());terminal.extend(state['terminal'].tolist())
                            if a.counts_only:
                                stage_bad+=sum(v for k,v in audit_stages(state,ref,a.sample_k).items() if not k.endswith('_count_sum'))
                                stages=[('vocabulary',[local_n-a.seed_count]*m,local_n)]
                                for j,(_,upper,counts) in enumerate(state['stages']):
                                    union=int(((upper>=state['threshold'][:,None])|state['seed_mask']).any(dim=0).sum().item())
                                    stages.append(('screening' if j==0 else f'refinement_{j}',counts.tolist(),union))
                                previous=[local_n]*m
                                for j,(name,nc,union) in enumerate(stages):
                                    rows=detail.setdefault(name,[])
                                    for r,c in enumerate(nc):
                                        total=c+a.seed_count
                                        line=dict(variant=variant,shards=a.shards,rank=rank,m=m,input_source=source,
                                            sample=sample,row=r,stage_index=j,stage=name,vocab_local=local_n,
                                            seeds=a.seed_count,nonseed_candidates=c,total_candidates=total,
                                            previous_candidates=previous[r],
                                            retained_vocab_pct=100*total/local_n,
                                            pruned_from_previous_pct=100*(1-total/previous[r]),
                                            batch_union=union)
                                        rows.append(line);raw.append(line);previous[r]=total
                            else:
                                # Same fixed sample in graph timing; audits above never timed.
                                start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                                start.record()
                                for _ in range(a.iters):graph.replay()
                                end.record();end.synchronize()
                                us.append(start.elapsed_time(end)*1000/a.iters)
                        common=dict(variant=variant,shards=a.shards,rank=rank,m=m,input_source=source,samples=a.samples)
                        audit=dict(bad_batches=bad,missing_topk=missing,bound_bad=bound_bad,list_bad=list_bad)
                        if a.counts_only:
                            for name,rows in detail.items():
                                values=sorted(z['total_candidates'] for z in rows)
                                row=dict(**common,stage_index=rows[0]['stage_index'],stage=name,vocab_local=local_n,
                                    rows=len(rows),mean_nonseed=statistics.mean(z['nonseed_candidates'] for z in rows),
                                    mean_candidates=statistics.mean(values),median_candidates=statistics.median(values),
                                    p95_candidates=values[math.ceil(.95*len(values))-1],max_candidates=max(values),
                                    mean_retained_vocab_pct=statistics.mean(z['retained_vocab_pct'] for z in rows),
                                    mean_pruned_from_previous_pct=statistics.mean(z['pruned_from_previous_pct'] for z in rows),
                                    mean_batch_union=statistics.mean(z['batch_union'] for z in rows[::m]),
                                    **audit,stage_audit_bad=stage_bad)
                                records.append(row);print(row,flush=True)
                        else:
                            mean=statistics.mean(us)
                            if variant=='progressive_int5':base[rank,m]=mean
                            row=dict(**common,iters=a.iters,
                                mean_candidate_graph_us=mean,median_candidate_graph_us=statistics.median(us),
                                speedup_vs_progressive=base[rank,m]/mean,mean_initial_nonseed=statistics.mean(initial),
                                mean_final_nonseed=statistics.mean(terminal),max_final_nonseed=max(terminal),**audit)
                            records.append(row);print(row,flush=True)
                            del graph
                        save()
                        del state,x,ref,target,lo,hi,rf,run
                    gc.collect();torch.cuda.empty_cache()
                del head;gc.collect();torch.cuda.empty_cache()
            del local_w,asset
        return 2 if any(r['bad_batches'] or r['missing_topk'] or r['bound_bad'] or r['list_bad'] or r.get('stage_audit_bad',0) for r in records) else 0

if __name__=='__main__':raise SystemExit(main())
