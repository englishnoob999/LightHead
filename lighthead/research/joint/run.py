"""Evaluate data-free scale objectives with the fused residual fused head and qualified rescore.
Only the checkpoint LM head is loaded. Local M1 F.linear is the reference.
"""
import argparse,gc,statistics,os
from pathlib import Path
from types import SimpleNamespace
from lighthead.utils.common import write,csvwrite,sha,quantile
from lighthead.quantization.joint.spec import DEFAULT, parse_variant, timing_summary, pareto, q, PLANES, segments, validate_counts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True);p.add_argument('--asset',type=Path,required=True);p.add_argument('--capture',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--trace-depth',action='store_true',help='instrument fused rows to record residual depth; timing includes telemetry stores');p.add_argument('--strict-cross-counts',action='store_true',help='also require identical eager/graph candidate counts (diagnostic, not a correctness requirement)');p.add_argument('--limit',type=int,default=128);p.add_argument('--timing-steps',type=int,default=384);p.add_argument('--sample-k',type=int,default=20);p.add_argument('--variants',nargs='+',default=list(DEFAULT),help='fused residual variant plus :norm15/:norm2/:weighted_l3/:norm243/:bound2/:bound15/:bound17, :signed, :qg64, :cap1024 etc.');p.add_argument('--profile-steps',type=int,default=0,help='separate eager stage event timings; not included in graph timings');p.add_argument('--holder-steps',type=int,default=0,help='separate initial-stage Holder diagnostic on evenly spaced inputs; not a runtime implementation');p.add_argument('--grid',type=int,default=9);p.add_argument('--iters',type=int,default=3);p.add_argument('--seed',type=int,default=106);p.add_argument('--auto-probes',type=int,default=8);p.add_argument('--auto-shapes',default='32,64,128,256,384,512,768,1024,1536,2048,3072,4096');p.add_argument('--auto-final-min',type=int,default=512);p.add_argument('--bench-iters',type=int,default=20);p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--trace-progress',action='store_true');p.add_argument('--joint-passes',type=int,default=1);p.add_argument('--progress-every',type=int,default=8)
    p.add_argument('--holder-residual-norms',type=int,nargs='+',choices=(2,3,4),
                   help='initial-bound diagnostics: residual norm with its dual activation norm')
    a=p.parse_args()
    if min(a.joint_passes,a.progress_every)<1:p.error('positive joint-passes and progress-every required')
    if a.holder_residual_norms is not None and a.holder_steps == 0:
        p.error('--holder-residual-norms requires --holder-steps')
    if not 1<=a.sample_k<=32 or min(a.limit,a.timing_steps,a.auto_probes,a.auto_final_min,a.bench_iters,a.rounds)<1 or a.auto_final_min>8192 or a.grid<2 or a.iters<0 or len(set(a.variants))!=len(a.variants) or a.profile_steps<0 or a.holder_steps<0:p.error('invalid ablation options')
    try: specs=[parse_variant(s) for s in a.variants]
    except ValueError as e:p.error(str(e))
    if len(set(specs))!=len(specs):p.error('duplicate effective variants')
    # Must be set before importing torch / creating CUDA context.
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',VLLM_MARLIN_USE_ATOMIC_ADD='0');os.environ.pop('VLLM_BATCH_INVARIANT',None)
    import torch
    import torch.nn.functional as F
    from lighthead.data.weights.prepare import load_model
    from lighthead.data.channel_layout.plan import layout
    from lighthead.native.qualification_tools.dispatch import qualify
    from lighthead.research.joint.head import TunedHead
    from lighthead.research.segmented.path import SegmentPath
    from lighthead.research.segmented.audit import audit_state
    from lighthead.kernels.rescore.rescore import effective_cap
    from lighthead.research.compact.path import CompactPath
    from lighthead.data.captures.data import load as load_capture
    if not torch.cuda.is_available():p.error('CUDA required')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    if hasattr(torch.backends.cuda.matmul,'allow_fp16_accumulation'):torch.backends.cuda.matmul.allow_fp16_accumulation=False
    a.out.mkdir(parents=True,exist_ok=False);result=dict(complete=False,model=str(a.model),asset_sha=sha(a.asset),source='capture' if a.capture else 'synthetic',capture=str(a.capture) if a.capture else None,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},variants=[],note='Standalone scale objective and fixed-capacity experiments. Runtime L2 certificate and fused segments unchanged from fused residual. Joint scale search and Lp exponent sweep; all fitting weight/norm-only; capture for evaluation only. Lp/Hölder objectives are offline proxies. Native shapes independently qualified. Independent actual graph and eager audits check all segment lists, final bounds, seed threshold, selected native bits and dense fallback. Fused interior has no list; optional trace records per-row exit depth and checks its membership. Trace timing includes instrumentation. No live integration. Timings exclude input copies; logical payload only when all stage counts known. P99.9 descriptive.')
    write(a.out/'summary.json',result);rows=[];profiles=[];holder_rows=[]
    with torch.inference_mode():
        if a.capture:
            a.device='cuda';asset,w,h,refs,labels=load_capture(a)
        else:
            asset=torch.load(a.asset,map_location='cpu',weights_only=True);w,meta=load_model(a.model,'cuda');refs=None
            if not asset.get('data_free') or asset.get('version')!=1 or any(asset['meta'][k]!=meta[k] for k in ('n','k','vocab','sha256_fp16')):raise RuntimeError('asset mismatch')
            if meta['n']!=meta['vocab']:raise RuntimeError('padded head unsupported in this local qualification')
            # Real-weight aligned and isotropic inputs, not sampled from a model.
            rng=torch.Generator(device='cpu').manual_seed(a.seed);h=[];labels=[]
            for i in range(a.limit):
                kind=i%4
                if kind==3:
                    ids=torch.randint(len(w),(a.sample_k,),generator=rng).to(w.device);z=w.index_select(0,ids).float().sum(0).cpu();z=z/z.square().mean().sqrt().clamp_min(1e-6)
                else:
                    z=torch.randn(w.shape[1],generator=rng)*(.125,1.,4.)[kind]
                    if kind==2:z[::2]*=2
                h.append(z.half());labels.append(('synthetic',i))
            h=torch.stack(h)
        if w.dtype!=torch.float16 or not w.is_contiguous() or w.shape[0]!=asset['meta']['vocab'] or w.shape[1]%128:raise RuntimeError('requires unpadded contiguous FP16 head with aligned hidden width')
        cfg=SimpleNamespace(group=128,align=128,grid=a.grid,iters=a.iters,batch=512,transform_rows=0,bound_size=256,hot=128,hot_size=16,ctas=512,warps=4,native_gather='fused',initial_backend='fused',compact_backend='stream',candidates=32,sample_k=a.sample_k,final_cap=max(4096,a.auto_final_min,*(s[8] for s in specs)),audit_stages=False,seed_gather='fused',seed_backend='hierarchical',check_backend='fused',rounding_guard='off',rescore_backend='native_fixed',auto_shapes=a.auto_shapes,auto_final_min=a.auto_final_min,auto_probes=a.auto_probes)
        requested={s[8] for s in specs if s[8]};cfg.auto_shapes=','.join(map(str,sorted(set(map(int,a.auto_shapes.split(',')))|requested|{a.auto_final_min})))
        dec=qualify(cfg,w,[32],True,True,a.out/'dispatch.json');cfg.seed_rows=dec['seed_rows']['32'];default_rows=dec['native_rows']
        eligible={r['rows'] for r in dec['records'] if r['kernel_match'] and r['bit_mismatch']==0 and r['tested_values']>0}
        if not requested<=eligible:raise RuntimeError(f'unqualified requested capacities {requested-eligible}; refusing comparison')
        n=len(w);first=h[:1].to(w.device);stock=lambda x:F.linear(x,w)
        # Paired local stock graph: fixed input address, same timing IDs.
        sx=first.clone()
        for _ in range(3):stock(sx)
        torch.cuda.synchronize();sg=torch.cuda.CUDAGraph()
        with torch.cuda.graph(sg):stock_buffer=stock(sx)
        def timed(graph):
            ts=[]
            for _ in range(a.rounds):
                start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record()
                for _ in range(a.bench_iters):graph.replay()
                end.record();end.synchronize();ts.append(start.elapsed_time(end)*1000/a.bench_iters)
            return statistics.median(ts)
        ng=asset['stats']['original']['norm'].to(w.device).double();timing_ids=set(torch.linspace(0,len(h)-1,min(a.timing_steps,len(h))).long().unique().tolist())
        profile_ids=set(torch.linspace(0,len(h)-1,min(a.profile_steps,len(h))).long().unique().tolist()) if a.profile_steps else set()
        cfg.holder_steps=a.holder_steps
        cfg.holder_residual_norms=a.holder_residual_norms
        holder_ids=set(torch.linspace(0,len(h)-1,min(a.holder_steps,len(h))).long().unique().tolist()) if a.holder_steps else set()
        for name,(bits,method,cta,tile,policy,group,objective,signed,requested_cap,qg,order,plane_obj,joint,jp) in zip(a.variants,specs):
            cfg.joint_mode=joint;cfg.joint_power=jp;cfg.joint_passes=a.joint_passes;cfg.quant_objective=objective;cfg.full_signed=signed;cfg.plane_objective=plane_obj;cfg.group=qg
            cfg.native_rows=requested_cap or default_rows
            sigma=asset['stats']['original'].get('residual')
            if objective.startswith('bound') and sigma is None:raise RuntimeError('asset lacks residual stats for bound proxy')
            cfg.proxy_sigma=sigma.to(w.device).double().abs() if sigma is not None else None
            l=layout(asset,'original',order,'norm',0,bits,6,cfg.group,cfg.align,'l2',w.device)
            cfg.first_ctas=cta;cfg.first_tile=tile;cfg.bound_size=group;cfg.trace_depth=a.trace_depth
            # Keep the existing eight hot groups when budget permits; g512 has only eight groups on Qwen3-8B.
            cfg.hot=min(128,max(0,((w.shape[1]+group-1)//group-1)*16))
            result['running_variant']=name;write(a.out/'summary.json',result)
            print('start',name,flush=True)
            cfg.audit_stages=False
            obj=TunedHead(cfg,w,l,ng,method,policy)
            path=SegmentPath(obj,first,stock,count_routes=True)
            timings=[];stock_times=[];counts=[];accepts=[];failures=[];sum_bound=0
            capacity=effective_cap(cfg,n,cfg.final_cap);seg=segments(policy,len(obj.planes))
            plane_row_bytes=[sum(z.numel()*z.element_size() for z in plane[:4])/n for plane in obj.planes]
            cfg.audit_stages=True
            for i in range(len(h)):
                if a.trace_progress:print(name,i,'eager audit',flush=True)
                x=h[i:i+1].to(w.device);ref=stock(x).flatten();values,good,cs,ups,lower,seed,keys=obj.path(x,cfg.final_cap)
                ec=[int(z.item()) for z in cs]
                ef=validate_counts(ec,n,len(seg));eager_ok=bool(good.item())
                iv=int((lower>ref).sum().item())+sum(int((u<ref).sum().item()) for u in ups);sum_bound+=iv
                ea,estage,eread=audit_state(obj.audit_state,ec,seg,capacity,ref,keys,values,eager_ok,a.sample_k)
                if i in holder_ids:
                    from lighthead.quantization.objectives.holder_screen import diagnose
                    for hr in diagnose(obj,x,ref,seed,obj.audit_state[4],a.sample_k):holder_rows.append(dict(method=name,step=i,**hr))
                if a.trace_progress:print(name,i,'graph audit',flush=True)
                replay,ok=path.probe(x)
                graph_c=[int(z.item()) for z in path.hold[2]]
                final=validate_counts(graph_c,n,len(seg))
                ga,stage,read=audit_state(path.audit_state,graph_c,seg,capacity,ref,path.keys,path.y,ok,a.sample_k)
                cross_bad=int(ec!=graph_c);route_bad=ea['total_bad']+ga['total_bad']+int(a.strict_cross_counts and cross_bad)
                c=graph_c;counts.append(stage)
                v=replay.flatten();mask=torch.isfinite(v);tau=ref.topk(a.sample_k).values[-1];truth=ref>=tau
                missing=int((truth&~mask).sum().item()) if ok else 0
                bad_keys=0
                if ok:
                    ids=path.keys[path.keys<n]
                    bad_keys=int((ids<0).sum().item())+int(ids.numel()-ids.unique().numel())+int((path.keys>n).sum().item())
                retained=int((v[mask].view(torch.int16)!=ref[mask].view(torch.int16)).sum().item()) if ok else 0
                fullbad=int((v.view(torch.int16)!=ref.view(torch.int16)).sum().item()) if not ok else 0
                forcedbad=0
                if i==0:
                    forced,accepted=path.probe(x,force=True);forcedbad=int(accepted)+int((forced.flatten().view(torch.int16)!=ref.view(torch.int16)).sum().item())
                capturebad=int((refs[i].flatten().to(w.device).view(torch.int16)!=ref.view(torch.int16)).sum().item()) if refs is not None else 0
                bad=route_bad+iv+missing+bad_keys+retained+fullbad+forcedbad+capturebad+int(not bool(torch.isfinite(ref).all().item()))
                accepts.append(ok);row=dict(method=name,step=i,request=str(labels[i][0]),source_step=labels[i][1],accepted=ok,initial_rows=c[0],final_rows=final,graph_segment_counts=':'.join(map(str,c)),eager_segment_counts=':'.join(map(str,ec)),route_bad=route_bad,interval_violations=iv,missing_topk_ties=missing,bad_keys=bad_keys,retained_bits_bad=retained,full_fallback_bits_bad=fullbad,forced_bits_bad=forcedbad,captured_reference_bits_bad=capturebad,cross_count_diff=cross_bad,cross_accept_diff=int(eager_ok!=ok),**{'eager_'+k:v for k,v in ea.items()},**{'graph_'+k:v for k,v in ga.items()})
                row.update({f'stage{j}_rows':v for j,v in enumerate(stage) if v is not None})
                row['selected_residual_payload_bytes']=sum(v*plane_row_bytes[j] for j,v in enumerate(read)) if all(v is not None for v in read) else None
                row['graph_us']=None;row['stock_us']=None
                rows.append(row)
                if cross_bad and not bad:
                    print('validated cross-execution count difference',name,i,ec,graph_c,flush=True)
                if bad:
                    state=path.audit_state
                    torch.save(dict(hidden=x.cpu(),ref=ref.cpu(),replay=v.cpu(),lower=lower.cpu(),uppers=[z.cpu() for z in ups],graph_upper=state[2].cpu(),graph_lower=state[1].cpu(),graph_seed=state[3].cpu(),graph_threshold=state[4].cpu(),graph_ids=[ii[:ct].cpu() for ii,ct in zip(state[0],graph_c)],graph_keys=path.keys.cpu(),graph_values=path.y.cpu(),row=row),a.out/'mismatch.pt');failures.append(row);csvwrite(a.out/'steps.csv',rows);result['failure']=row;write(a.out/'summary.json',result);raise RuntimeError(str(row))
                if i in timing_ids:
                    if a.trace_progress:print(name,i,'timing',flush=True)
                    # Graph already captured with audit_stages=False; timing
                    # never runs the eager bound audit or copies input.
                    path.x.copy_(x);sx.copy_(x);torch.cuda.synchronize()
                    if i%2:timings.append(timed(path.graph));stock_times.append(timed(sg))
                    else:stock_times.append(timed(sg));timings.append(timed(path.graph))
                    row['graph_us']=timings[-1];row['stock_us']=stock_times[-1]
                if i in profile_ids:
                    cfg.audit_stages=False
                    try:
                        obj.path(x,cfg.final_cap,profile=True)
                        profiles.append(dict(method=name,step=i,accepted=ok,**obj.profile_us))
                    finally:cfg.audit_stages=True
                if (i+1)%a.progress_every==0 or i+1==len(h):print(name,i+1,len(h),flush=True)
            total=len(h);vr=rows[-total:];payload=[r['selected_residual_payload_bytes'] for r in vr]
            summary=dict(holder_diagnostic_mib=obj.holder_tables.bytes()/2**20 if obj.holder_tables is not None else 0,method=name,status='passed',quant_objective=objective,full_signed=signed,quant_group=qg,quant_order=order,plane_objective=plane_obj,joint_mode=joint,joint_power=jp,joint_passes=a.joint_passes,**obj.proxy_moments,policy=policy,segments=str(seg),bound_size=group,bound_groups=obj.ng,trace_depth=a.trace_depth,capacity=capacity,base_bits=bits,planes=list(PLANES[method]),nominal_bits=bits+sum(PLANES[method]),first_ctas=cta,first_tile=tile,rows=total,accepted=sum(accepts),fallback=total-sum(accepts),fallback_rate=1-sum(accepts)/total,interval_violations=sum_bound,initial_rows_p50=q([c[0] for c in counts],.5),initial_rows_p95=q([c[0] for c in counts],.95),final_rows_p50=q([r['final_rows'] for r in vr],.5),final_rows_p95=q([r['final_rows'] for r in vr],.95),final_rows_max=max(r['final_rows'] for r in vr),weight_mib=obj.weight_bytes/2**20,metadata_mib=obj.meta_bytes/2**20,residual_mib=sum(obj.plane_bytes)/2**20,additional_mib=(obj.weight_bytes+obj.meta_bytes+sum(obj.plane_bytes))/2**20,selected_residual_payload_mib_mean=statistics.mean(payload)/2**20 if all(v is not None for v in payload) else None,selected_residual_payload_mib_p95=q(payload,.95)/2**20 if all(v is not None for v in payload) else None,retained_bits_bad=0,missing_topk_ties=0,**timing_summary(vr))
            for j in range(len(counts[0])):
                z=[c[j] for c in counts if c[j] is not None]
                summary.update({f'stage{j}_observed_inputs':len(z),f'stage{j}_rows_mean':statistics.mean(z) if z else None,f'stage{j}_rows_p50':q(z,.5),f'stage{j}_rows_p95':q(z,.95),f'stage{j}_rows_max':max(z) if z else None})
            summary['route_bad']=sum(r['route_bad'] for r in vr)
            for key in ('cross_count_diff','cross_accept_diff','eager_total_bad','graph_total_bad','graph_actual_bounds_bad','graph_stage_missing_topk','graph_packed_value_bad','graph_trace_bad','graph_stage_list_bad','graph_threshold_bad'):
                summary[key]=sum(r.get(key,0) for r in vr)
            result['variants'].append(summary);result['pareto']=pareto(result['variants']);result.pop('running_variant',None)
            if holder_rows:
                from lighthead.quantization.objectives.holder_screen import summarize
                csvwrite(a.out/'holder_steps.csv',holder_rows);csvwrite(a.out/'holder_summary.csv',summarize(holder_rows))
            csvwrite(a.out/'steps.csv',rows);csvwrite(a.out/'ablation.csv',result['variants']);csvwrite(a.out/'eager_stages.csv',profiles);write(a.out/'summary.json',result);print(summary,flush=True)
            CompactPath.latest=None
            del path,obj;gc.collect();torch.cuda.empty_cache()
        result['complete']=True;write(a.out/'summary.json',result)
if __name__=='__main__':main()
