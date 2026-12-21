#!/usr/bin/env python3
"""Compare progressive vs split/fused/persistent with actual vLLM E2E runs.

Each arm runs the existing verified benchmark on one pinned checkpoint, same
requests/lengths/seeds, and obtains its own Stock reference. The aggregate
compares absolute LightHead throughput against progressive, never speedup ratios
with different denominators. Failed/mismatched arms remain visible.
"""
import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path
from lighthead.integration.defaults import benchmark_multiprocessing_override,BENCHMARK_MP_HELP

def read(path):
    return json.loads(path.read_text())

def save_csv(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def token_agreement(ref,actual):
    if len(ref)!=len(actual) or any(len(x)!=len(y) for x,y in zip(ref,actual)):
        raise ValueError('cross-arm token alignment/length mismatch')
    return sum(a==b for x,y in zip(ref,actual) for a,b in zip(x,y)),sum(map(len,ref))

def collect(root,arm,baseline):
    man=read(root/'manifest.json')
    if not man.get('complete') or not (root/'summary.csv').is_file():
        raise ValueError('incomplete benchmark manifest or missing summary')
    by={(int(r['c']),int(r['repeat'])):r for r in csv.DictReader((root/'summary.csv').open())}
    rows=[]
    for c in sorted({j['c'] for j in man['jobs']}):
        jobs=[j for j in man['jobs'] if j['c']==c]
        stock=[j for j in jobs if j['mode']=='stock']
        speeds=[j for j in jobs if j['mode']=='speed']
        if not stock or not speeds:raise ValueError(f'missing arm data C={c}')
        def file(job,name):return root/job['path']/name
        work=read(root/f'c{c}'/'workload.json')
        stock_rates=[read(file(j,'result.json'))['tok_s'] for j in stock]
        stock_tokens=read(file(stock[0],'tokens.json'))
        ref=baseline.get(c)
        if ref is not None and work!=ref['workload']:
            raise ValueError(f'workload differs from progressive C={c}')
        if arm=='progressive':
            ref=dict(workload=work,stock_tokens=stock_tokens,
                     tokens=read(file(speeds[0],'tokens.json')))
        rates=[];fast=attempts=total=match=positions=0;statuses=[];diagnostic=[];union_sum=0;union_steps=0;local_fused=local_tiled=local_terminal=local_terminal_valid=local_head_rows=0;primary=rescue=dense=full=sampler_retry=0
        for j in speeds:
            detail=by[c,j['repeat']];z=read(file(j,'result.json'))
            rates.append(z['tok_s']);fast+=z['compact_fast_tokens'];attempts+=z['attempted_tokens'];total+=z['tokens']
            primary+=z.get('primary_rows',z['compact_fast_tokens']);rescue+=z.get('sparse_rescue_rows',0)
            fb=z.get('fallback',{})
            dense+=fb.get('dense_fallback_rows',z.get('dense_fallback_rows',0));full+=fb.get('full_stock_rows',z.get('full_stock_rows',z['attempted_tokens']-z['compact_fast_tokens']));sampler_retry+=fb.get('compact_sampler_rescue_rows',z.get('compact_sampler_rescue_rows',0))
            statuses.append(detail['status']);diagnostic.append(detail['diagnostic_status'])
            if ref is not None:
                x,y=token_agreement(ref['tokens'],read(file(j,'tokens.json')))
                match+=x
                positions+=y
            # Existing union counter is per replay, not the per-row final count.
            diagnostics=read(file(j,'diagnostics.json'))
            if isinstance(diagnostics,list):
                # Local packed union PER RANK; never mistake the packed union
                # for the number of candidates per token or the wire width.
                for rank in diagnostics:
                    for m in z['qualified_ms']:
                        shape=rank['shapes'][str(m)]
                        union_sum+=shape.get('union_sum',0)
                        union_steps+=shape.get('union_measured_steps',shape.get('local_steps',0) if z.get('tp2_query_mode') not in ('direct_tiled','direct_fused','direct_fused_global') else 0)
                        local_fused+=shape.get('rank_local_fused_rows',0);local_tiled+=shape.get('rank_local_tiled_rows',0)
                        local_terminal+=shape.get('rank_local_terminal_candidates',0);local_terminal_valid+=shape.get('rank_local_terminal_valid_rows',0)
                        local_head_rows+=shape.get('rank_local_head_rows',0)
            else:
                counters=diagnostics['counts']
                for m in z['qualified_ms']:
                    union_sum+=counters.get(f'lighthead_runtime_m{m}_candidate_sum',0)
                    union_steps+=counters.get(f'lighthead_runtime_m{m}_attempted',0)
        mean=statistics.mean(rates)
        query_mode=z.get('tp2_query_mode')
        seed_mode=z.get('tp2_seed_mode','native')
        if arm=='progressive':
            ref['mean']=mean;baseline[c]=ref
        seed_reference=None
        if ref is not None and query_mode in ('hybrid_tiled','direct_tiled','direct_fused'):
            seed_rates=ref.setdefault('native_seed_rates',{})
            if seed_mode=='native':seed_rates[query_mode]=mean
            seed_reference=seed_rates.get(query_mode)
        direct_ref=None
        if ref is not None and query_mode in ('direct_fused','direct_fused_global') and seed_mode=='native':
            if query_mode=='direct_fused':ref['direct_fused_rate']=mean
            direct_ref=ref.get('direct_fused_rate')
        rows.append(dict(variant=arm,tp1_rescore_mode=z.get('tp1_rescore_mode','native') if not isinstance(diagnostics,list) else None,tp2_query_mode=query_mode,tp2_seed_mode=seed_mode,tp=len(diagnostics) if isinstance(diagnostics,list) else 1,c=c,speed_repeats=len(rates),stock_mean_tok_s=statistics.mean(stock_rates),
            mean_tok_s=mean,median_tok_s=statistics.median(rates),min_tok_s=min(rates),max_tok_s=max(rates),
            gain_vs_progressive_pct=100*(mean/ref['mean']-1) if ref is not None else None,
            gain_vs_direct_fused_pct=100*(mean/direct_ref-1) if direct_ref is not None else None,
            gain_vs_native_seed_pct=100*(mean/seed_reference-1) if seed_reference is not None else None,
            gain_vs_own_stock_pct=100*(mean/statistics.mean(stock_rates)-1),
            fast_coverage_pct=100*fast/total if total else 0,
            fallback_pct_of_attempted=100*(attempts-fast)/attempts if attempts else None,
            dense_head_pct_of_attempted=100*(dense+full)/attempts if attempts else None,unattempted_tokens=total-attempts,
            attempted_tokens=attempts,compact_fast_tokens=fast,total_tokens=total,
            primary_rows=primary,sparse_rescue_rows=rescue,dense_fallback_rows=dense,full_stock_rows=full,compact_sampler_rescue_rows=sampler_retry,
            mean_packed_union=union_sum/union_steps if union_steps and z.get('tp1_rescore_mode')!='direct_fused' else None,
            mean_max_query_candidates=union_sum/union_steps if union_steps and z.get('tp1_rescore_mode')=='direct_fused' else None,
            rank_local_fused_rows=local_fused if local_head_rows else None,rank_local_tiled_rows=local_tiled if local_head_rows else None,
            mean_terminal_nonseed=local_terminal/local_terminal_valid if local_terminal_valid else None,
            rank_local_fused_pct=100*local_fused/local_head_rows if local_head_rows else None,
            token_match_vs_progressive_pct=100*match/positions if positions else None,
            stock_matches_progressive=(stock_tokens==ref['stock_tokens']) if ref is not None else None,
            stock_reference_match=all(x=='MATCH' for x in statuses),
            diagnostic_status=';'.join(sorted(set(diagnostic)))))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--model',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--tp',type=int,choices=[1,2],default=1)
    p.add_argument('--allow-multiprocessing',action='store_true',help=BENCHMARK_MP_HELP)
    p.add_argument('--batch-sizes',nargs='+',type=int,default=[1,2,4,8,16,32,64])
    p.add_argument('--high-bits',nargs='+',type=int,choices=range(3,9),default=[5,6,7,8],help='8 = direct INT8, no refinement')
    p.add_argument('--tp1-rescore-optimize',action='store_true',help='Compare TP1 native union and experimental direct fused rescore')
    p.add_argument('--tp2-query-optimize',action='store_true',help='Compare the two TP2 query rescore modes with the batch fallback')
    p.add_argument('--tp2-query-modes',nargs='+',choices=['direct_fused','direct_fused_global'],help='Select query variants for --tp2-query-optimize')
    p.add_argument('--tp2-seed-optimize',action='store_true',help='Compare native gathered seed GEMM with rowwise and split-K seed projections (TP2)')
    p.add_argument('--tp2-seed-query-mode',choices=['direct_fused'],default=None)
    p.add_argument('--tp2-seed-modes',nargs='+',choices=['native','rowwise','rowwise_splitk'])
    p.add_argument('--tp2-query-fallback-only',action='store_true',help='Compare progressive baseline against query-local rescue only (TP2)')
    p.add_argument('--modes',nargs='+',choices=['split','fused','persistent'],default=['split'])
    p.add_argument('--tiles',nargs='+',type=int,choices=[16,32,64,128],default=[32])
    p.add_argument('--input-len',type=int,default=128);p.add_argument('--output-len',type=int,default=512)
    p.add_argument('--max-model-len',type=int,default=1024);p.add_argument('--waves',type=int,default=4)
    p.add_argument('--stock-repeats',type=int,default=1);p.add_argument('--speed-repeats',type=int,default=1)
    p.add_argument('--seed',type=int,default=1270000);p.add_argument('--seed-count',type=int,default=32)
    p.add_argument('--sample-k',type=int,default=20);p.add_argument('--top-p',type=float,default=.95)
    p.add_argument('--temperature',type=float,default=.6);p.add_argument('--workspace',choices=['shared','private'],default=None,help='Default shared on TP1, private on TP2')
    p.add_argument('--tp2-capacity-policy',choices=['reference','adaptive'],default='reference')
    p.add_argument('--tp2-capacity',type=int,choices=[0,64,96,128,192,256,384,512,768,1024,1536,2048],default=0)
    p.add_argument('--linear-backend',choices=['marlin','humming'],default='marlin')
    p.add_argument('--gpu-memory-utilization',type=float,default=.6)
    p.add_argument('--kv-cache-memory-bytes',type=int,default=4294967296)
    p.add_argument('--staggered',action='store_true',help='Default fixed lengths isolate exact M; staggered needs all intermediate shapes')
    p.add_argument('--audit',action='store_true',help='After each E2E arm run separate same-state full Head audit')
    p.add_argument('--assume-rn',action='store_true',required=True)
    a=p.parse_args()
    try:
        a.multiprocessing_override=benchmark_multiprocessing_override(a.allow_multiprocessing)
    except ValueError as exc:p.error(str(exc))
    if a.multiprocessing_override:
        print('[refinement matrix] WARNING: timing-only override; token mismatches remain reported.',flush=True)
    if a.tp2_query_modes and not a.tp2_query_optimize:p.error('--tp2-query-modes requires --tp2-query-optimize')
    if (a.tp2_seed_query_mode or a.tp2_seed_modes) and not a.tp2_seed_optimize:p.error('seed settings require --tp2-seed-optimize')
    matrix_count=sum((a.tp1_rescore_optimize,a.tp2_query_fallback_only,a.tp2_query_optimize,a.tp2_seed_optimize))
    if matrix_count>1:p.error('choose one query/seed matrix option')
    if a.tp1_rescore_optimize and (a.tp!=1 or a.audit):p.error('TP1 rescore matrix requires TP1 without strict head audit')
    if matrix_count and not a.tp1_rescore_optimize and (a.tp!=2 or a.audit):p.error('query/seed matrix requires TP2 and no strict head audit')
    bs=sorted(set(a.batch_sizes));maximum=max(bs)
    if not 1<=min(bs)<=maximum<=64 or not 1<=a.sample_k<=a.seed_count<=256 or maximum*a.seed_count>2048:
        p.error('invalid batch/seed geometry')
    if min(a.stock_repeats,a.speed_repeats,a.waves,a.input_len,a.output_len)<=0:
        p.error('positive repeat/length counts required')
    from lighthead.integration.vllm.contract import resolve_evaluation_model
    from lighthead.core.metadata.split_variant import variant_name
    model,_=resolve_evaluation_model(a.model)
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    bench=Path(__file__).resolve().with_name('benchmark_speed.py')
    audit=bench.with_name('verify_same_state.py')
    common=[sys.executable,str(bench),'--model',str(model),'--assume-rn','--tp',str(a.tp),'--dtype','half','--batch-sizes',*map(str,bs),
            '--max-m',str(maximum)]
    if a.allow_multiprocessing:common+=['--allow-multiprocessing']
    if not a.multiprocessing_override:common+=['--require-match']
    if not a.staggered:common+=['--fixed-m','--head-shapes',*map(str,bs)]
    else:common+=['--head-shapes',*map(str,range(1,maximum+1))]
    for k in ('input_len','output_len','max_model_len','waves','stock_repeats','speed_repeats','seed','seed_count','sample_k','top_p','temperature','linear_backend','gpu_memory_utilization','kv_cache_memory_bytes','tp2_capacity_policy','tp2_capacity'):
        common+=['--'+k.replace('_','-'),str(getattr(a,k))]
    if a.workspace is not None:common+=['--workspace',a.workspace]
    arms=[('progressive',['--no-tp2-query-fallback'] if matrix_count and a.tp==2 else [])]
    if a.tp1_rescore_optimize:arms.append(('progressive_direct_fused',['--tp1-rescore-mode','direct_fused']))
    if a.tp2_query_fallback_only:arms.append(('progressive_query_direct_fused',['--tp2-query-fallback','--tp2-query-mode','direct_fused']))
    if a.tp2_query_optimize:
        modes=list(dict.fromkeys(a.tp2_query_modes or ['direct_fused','direct_fused_global']))
        if 'direct_fused_global' in modes:
            if 'direct_fused' in modes:modes.remove('direct_fused')
            modes.insert(modes.index('direct_fused_global'),'direct_fused')
        for mode in modes:
            name='progressive_query_'+mode
            arms.append((name,['--tp2-query-fallback','--tp2-query-mode',mode]))
    if a.tp2_seed_optimize:
        mode=a.tp2_seed_query_mode or 'direct_fused'
        # Always put the like-for-like native seed reference first.
        for seed_mode in dict.fromkeys(['native']+(a.tp2_seed_modes or ['rowwise','rowwise_splitk'])):
            name='progressive_query_'+mode+('' if seed_mode=='native' else '_seed_'+seed_mode)
            arms.append((name,['--tp2-query-fallback','--tp2-query-mode',mode,'--tp2-seed-mode',seed_mode]))
    for b in ([] if matrix_count else sorted(set(a.high_bits))):
        if b==8:
            arms.append((variant_name(8),['--split-int8-high-bits','8']))
            continue
        for mode in dict.fromkeys(a.modes):
            for tile in ([32] if mode=='split' else sorted(set(a.tiles))):
                arms.append((variant_name(b,mode,tile),['--split-int8-high-bits',str(b),'--split-int8-mode',mode,'--split-int8-tile',str(tile)]))
    rows=[];runs=[];baseline={};failed=False
    def persist():
        save_csv(out/'comparison.csv',rows)
        (out/'matrix.json').write_text(json.dumps(dict(model=str(model),batch_sizes=bs,settings=vars(a)|{'out':str(out)},runs=runs),indent=2))
    for arm,flags in arms:
        folder=out/arm
        print(f'\n[refinement matrix] {arm}',flush=True)
        rc=subprocess.run(common+flags+['--out',str(folder)]).returncode
        entry=dict(variant=arm,returncode=rc,path=str(folder))
        try:
            result=collect(folder,arm,baseline);rows.extend(result)
            if len(result)!=len(bs) or any(r['speed_repeats']!=a.speed_repeats for r in result):
                raise ValueError('incomplete matrix coverage')
            if any(r['token_match_vs_progressive_pct']!=100 or not r['stock_matches_progressive'] for r in result):
                entry['cross_arm_mismatch']=True
                if not a.multiprocessing_override:failed=True
            for r in result:
                print(f"{arm:30s} C={r['c']:2d} {r['mean_tok_s']:8.2f} tok/s | vs progressive {r['gain_vs_progressive_pct']}% | fast {r['fast_coverage_pct']:.2f}%",flush=True)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            entry['report_error']=str(exc);failed=True
        if a.audit and (folder/'manifest.json').is_file() and read(folder/'manifest.json').get('complete'):
            entry['audit_returncode']=subprocess.run([sys.executable,str(audit),'--from-run',str(folder),'--out',str(out/(arm+'_audit')),'--assume-rn']+(['--audit-head'] if a.tp==1 else [])).returncode
        failed|=bool(rc or entry.get('audit_returncode',0))
        runs.append(entry);persist()
    print(f'Comparison: {out/"comparison.csv"}; run status: {out/"matrix.json"}',flush=True)
    return 2 if failed else 0

if __name__=='__main__':raise SystemExit(main())
