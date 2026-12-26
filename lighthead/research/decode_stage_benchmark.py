"""Measure ordinary HTTP decode spans on the real Stock and LightHead routes."""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shlex
import statistics
import sys
from . import server_benchmark as b,server_matrix as matrix
from lighthead.utils.common import write,csvwrite

DEFAULT_CASES=tuple(c for c in matrix.cases() if c.tp==2 and c.model in (matrix.QWEN36,matrix.GEMMA))
CASES=DEFAULT_CASES+(matrix.Case("qwen4_35b_plain_tp2",matrix.QWEN4,2,"bfloat16",7,4,.9),)


def parser():
    p=matrix.parser()
    p.description=__doc__
    p.set_defaults(out=Path('runs/moe_decode_stages'),repeats=1)
    p.add_argument('--case',nargs='+',choices=[c.key for c in CASES],default=[c.key for c in DEFAULT_CASES])
    p.add_argument('--bf16-stock-precision',action='store_true',help='Preserve Stock BF16 reduction permission for the LightHead arm')
    p.add_argument('--model-graph-breakdown',action='store_true',help='Profile model CUDA Graph spans and host request-admission time (diagnostic only)')
    p.add_argument('--dense-topk-triton',action='store_true',help='Replace dense-rescue ATen Top-k with exact hierarchical Triton Top-k')
    p.add_argument('--explicit-dense-lt',action='store_true',help='Experimental BF16 TP2: use prequalified explicit workspace for dense rescue')
    p.add_argument('--late-head-init',action='store_true',help='Experimental: initialize LH after actual model Graph capture')
    p.add_argument('--nccl-graph-only',action='store_true',help='Stock with tiny retained NCCL and conditional CUDA Graphs, no LH head assets')
    p.add_argument('--nccl-group-only',action='store_true',help='Stock model with only the dedicated TP2 NCCL group created and eagerly warmed')
    p.add_argument('--startup-cut',nargs='+',choices=('metadata','native','warmup','captured','single_replay','single_replay_local','single_replay_no_if','single_replay_empty_if','single_replay_keep_tiled','single_replay_keep_dense','single_replay_keep_sampler','single_replay_keep_dense_gemm','single_replay_keep_dense_post','single_replay_keep_dense_no_topk','single_replay_side','bypass_replayed','forced_replayed','replayed','collective'),help='Stock-only startup bisection through the named phase(s), after actual model Graph capture')
    p.add_argument('--release-initialized-stock',action='store_true',help='Fully initialize LH after model capture, release head graphs/weights/workspaces, then run original Stock sampler')
    p.add_argument('--initialized-stock-only',action='store_true',help='Allocate and qualify LH graphs, but use only Native sampling at runtime')
    p.add_argument('--profile-concurrency',nargs='+',type=int,help='Measure a subset of --concurrency without changing graph capture shapes')
    p.add_argument('--every',type=int,default=8,help='Sample one out of every N pure decode steps')
    p.add_argument('--min-samples',type=int,default=5)
    return p


def case_args(a,c,out):
    if c.key=="qwen4_35b_plain_tp2" and a.qwen4_model!=c.model:
        from dataclasses import replace
        c=replace(c,model=a.qwen4_model)
    cmd=matrix.command(a,c,out)
    return b.parser().parse_args(cmd[2:]+['--tp2-device-fallback']+(['--bf16-stock-precision'] if getattr(a,'bf16_stock_precision',False) else [])+(['--tp2-late-head-init'] if getattr(a,'late_head_init',False) else [])+(['--tp2-explicit-dense-lt'] if getattr(a,'explicit_dense_lt',False) else [])+(['--tp2-dense-topk-triton'] if getattr(a,'dense_topk_triton',False) else []))


def measured_concurrency(a):
    return a.profile_concurrency or a.concurrency


def profile_modes(a):
    if a.startup_cut:return tuple('cut_'+stage for stage in a.startup_cut)
    if a.release_initialized_stock:return ('released_stock',)
    if a.nccl_graph_only:return ('nccl_graph_only',)
    if a.nccl_group_only:return ('nccl_group_only',)
    return ('initialized_stock',) if a.initialized_stock_only else ('stock','lighthead')


def paired_rows(folder,tp=2):
    """Join the same scheduler step on every rank, not unrelated percentiles."""
    by_rank={}
    for rank in range(tp):
        path=folder/f'rank{rank}.jsonl'
        rows={}
        if not path.is_file():return []
        for line in path.read_text().splitlines():
            try:r=json.loads(line)
            except ValueError:continue  # interrupted final line
            key=(r['phase'],int(r['step']),int(r['m']))
            if int(r['rank'])!=rank or key in rows:raise ValueError('ambiguous profile rank/step')
            rows[key]=r
        by_rank[rank]=rows
    keys=set.intersection(*(set(x) for x in by_rank.values()))
    out=[]
    for key in sorted(keys):
        peers=[x[key] for x in by_rank.values()]
        if len({p['nested'] for p in peers})!=1:continue
        # For each step choose the slower rank's whole span, and use that
        # very rank's components. Never sum or separately maximize stages.
        slow=max(peers,key=lambda z:z['total_us'])
        out.append(dict(slow,critical_rank=slow['rank']))
    return out


def aggregate(rows):
    groups=defaultdict(list)
    for r in rows:groups[(int(r['phase'][1:]),r['m'])].append(r)
    answer=[]
    for (c,m),rs in sorted(groups.items()):
        mean=lambda k:statistics.mean(r[k] for r in rs)
        total=mean('total_us');sample=mean('head_sample_us')
        head=statistics.mean(r['stock_head_us'] for r in rs) if all(r['stock_head_us'] is not None for r in rs) else None
        row=dict(c=c,m=m,samples=len(rs),total_us=total,
            model_other_us=mean('model_other_us'),inter_call_gap_us=mean('inter_call_gap_us'),
            head_sample_us=sample,head_sample_pct=100*sample/total,
            stock_head_us=head,stock_sample_other_us=sample-head if head is not None else None,
            theoretical_speedup_pct=100*(total/(total-sample)-1) if total>sample else None)
        if any('model_graph_observed' in r for r in rs):
            graph=[r for r in rs if r.get('model_graph_observed')]
            def present_mean(rr,k):
                return statistics.mean(r[k] for r in rr) if rr and all(r.get(k) is not None for r in rr) else None
            row.update(model_graph_samples=len(graph),model_graph_pct=100*len(graph)/len(rs),
                       model_graph_subset_other_us=present_mean(graph,'model_other_us'))
            for k in ('model_graph_calls','model_graph_us','model_before_graph_us',
                      'model_outside_graph_after_us','model_graph_submit_cpu_us'):
                row[k]=present_mean(graph,k)
            for k in ('model_execute_host_us','model_policy_calls','model_policy_cpu_us','model_graph_missed','context_mean','context_max'):
                row[k]=present_mean(rs,k)
        answer.append(row)
    return answer


def summarize(a,records,states):
    if records:csvwrite(a.out/'decode_stages.csv',records)
    write(a.out/'decode_stage_status.json',states)
    lines=['# Ordinary server decode stage profile','',
           'GPU stream spans, untimed diagnostic, matched TP ranks; exact M=C rows only in this table.','',
           '| Model | C/M | Stock samples | LH samples | Stock total µs | Stock LM head µs | Stock sample path µs | Stock head+sample % | LH total µs | LH sample path µs | LH head+sample % | Ideal Stock max gain* | Remaining LH max gain* |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(v):return '—' if v is None else f'{v:.1f}'
    lookup={(r['case'],r['mode'],r['c'],r['m']):r for r in records}
    for case in a.case:
        for c in measured_concurrency(a):
            s=lookup.get((case,'stock',c,c),{});l=lookup.get((case,'lighthead',c,c),{})
            sc=s.get('samples',0);lc=l.get('samples',0)
            # No Amdahl claim from a tiny sample. Raw data remain in CSV.
            if sc<a.min_samples:s={}
            if lc<a.min_samples:l={}
            vals=[case,str(c),str(sc),str(lc),fmt(s.get('total_us')),fmt(s.get('stock_head_us')),
                  fmt(s.get('head_sample_us')),fmt(s.get('head_sample_pct')),fmt(l.get('total_us')),
                  fmt(l.get('head_sample_us')),fmt(l.get('head_sample_pct')),fmt(s.get('theoretical_speedup_pct')),
                  fmt(l.get('theoretical_speedup_pct'))]
            lines.append('| '+' | '.join(vals)+' |')
    lines+=['','* Ideal Amdahl gain (%) IF the entire corresponding Stock or LH sample path cost vanished and all other step cost stayed unchanged. Not an end-to-end throughput prediction. Similar bound for head-only is smaller.',
            'Sample path contains LM head, sampling, packet communications and runner bookkeeping; it is not the sampling kernel alone. LH fused path is not separable here.',
            'Model/other and inter-call gap are reported separately in decode_stages.csv. Span includes current-stream idle time and relevant waits; excludes HTTP queueing and cross-request overlap.',
            'Exact-M samples come from pure decode only; missing/too few samples are shown as —. Inspect per-case server.log for optional device replay evidence.',
            'Do not use diagnostic client throughput as a performance comparison.']
    if a.nccl_graph_only:
        lines+=['','NCCL graph only: Stock plus small retained NCCL/conditional Graphs, both predicates validated at startup; no LightHead head assets.']
    if a.nccl_group_only:
        lines+=['','NCCL group only: original Stock model/sampler, extra dedicated NCCL communicator eagerly initialized after model capture; no LightHead assets or head graphs.']
    if a.startup_cut:
        lines+=['','Startup bisection: initialize only through the selected real LH startup phase after model capture, retain resources, and use original Stock sampling.']
    elif a.release_initialized_stock:
        lines+=['','Released Stock: initialize and qualify LH after model capture, then release LH resources and run original Stock sampler; extra NCCL group retained.']
    elif a.initialized_stock_only:
        lines+=['','Initialized Stock arm: LightHead initialized normally but all runtime sampling uses the original vLLM sampler. Compare the graph breakdown with ordinary Stock and LightHead profiles.']
    if getattr(a,'model_graph_breakdown',False):
        graph_keys=('model_graph_subset_other_us','model_graph_us','model_before_graph_us',
                    'model_outside_graph_after_us','model_graph_submit_cpu_us')
        host_keys=('model_execute_host_us','model_policy_cpu_us')
        lines+=['','## Model CUDA Graph breakdown (µs)','',
                '| Case | C/M | Mode | Observed graph / total | Model other (graph subset) | Graph span | Before graph | After/between graphs | Graph submit CPU | Execute CPU* | Policy CPU* |',
                '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for case in a.case:
            for c in measured_concurrency(a):
                for mode in profile_modes(a):
                    r=lookup.get((case,mode,c,c),{})
                    n=r.get('samples',0);g=r.get('model_graph_samples',0)
                    vals=[case,str(c),mode,f'{g}/{n}']
                    vals += [fmt(r.get(k)) if g>=a.min_samples else '—' for k in graph_keys]
                    vals += [fmt(r.get(k)) if n>=a.min_samples else '—' for k in host_keys]
                    lines.append('| '+' | '.join(vals)+' |')
        lines+=['','Graph span is the current-stream interval around observed model CUDA Graph replay(s), not a sum of kernel durations. Before + Graph + After/between = model other on the observed subset.',
                'No graph observation (including other-stream replays) means missing, not zero. Sampler replay is excluded. Graph and Stock/LH samples may see different context/token states; mean and maximum context lengths are recorded in CSV.',
                '* Execute and Policy are host wall times (nested sampling excluded from Execute), not additive to GPU spans. Policy is only the LightHead scheduler eligibility check; zero means no calls observed. Graph submit CPU is measured inside the graph subset. Compare only states with similar graph coverage.']
    for state in states:
        if state['mode']=='lighthead':
            ev=state.get('device_evidence') or {}
            n=ev.get('total_rows',0)
            rate=f"{100*ev.get('replayed_rows',0)/n:.2f}%" if n else "unobserved"
            lines.append(f"- {state['case']}: device replay {rate}; {state['error'] or 'profile collected'}")
        elif state['mode']=='nccl_graph_only':
            lines.append(f"- {state['case']}: NCCL graph control; {state['error'] or 'Stock-only, extra graphs confirmed on all ranks'}")
        elif state['mode']=='nccl_group_only':
            lines.append(f"- {state['case']}: NCCL group control; {state['error'] or 'Stock-only, extra group confirmed on all ranks'}")
        elif state['mode'].startswith('cut_'):
            lines.append(f"- {state['case']}: {state['mode']}; {state['error'] or 'startup phase and Native-only runtime confirmed on all ranks'}")
        elif state['mode']=='released_stock':
            lines.append(f"- {state['case']}: released Stock; {state['error'] or ('partial allocator release; Native-only runtime confirmed' if state.get('partial_release') else 'LH release and Native-only runtime confirmed on all ranks')}")
        elif state['mode']=='initialized_stock':
            lines.append(f"- {state['case']}: initialized Stock; {state['error'] or 'Native-only runtime confirmed on all ranks'}")
    (a.out/'decode_stages.md').write_text('\n'.join(lines)+'\n')


def main(argv=None):
    a=parser().parse_args(argv);matrix.validate(a)
    if a.startup_cut:
        if a.release_initialized_stock or len(set(a.startup_cut))!=len(a.startup_cut):raise ValueError('startup cut phases must be unique and exclude release')
        a.initialized_stock_only=True;a.late_head_init=True
    if a.release_initialized_stock:
        a.initialized_stock_only=True;a.late_head_init=True
    if a.every<1 or a.min_samples<1:raise ValueError('positive sampling interval and minimum samples required')
    if not set(measured_concurrency(a))<=set(a.concurrency):raise ValueError('profile concurrency must be a subset of capture concurrency')
    if (a.nccl_group_only or a.nccl_graph_only) and (a.initialized_stock_only or a.late_head_init or (a.nccl_group_only and a.nccl_graph_only)):raise ValueError('NCCL controls are mutually exclusive and exclude LH initialization')
    if a.initialized_stock_only or a.nccl_group_only or a.nccl_graph_only:a.model_graph_breakdown=True
    a.out=a.out.resolve();a.input_dataset=a.input_dataset.resolve()
    if a.dry_run:
        for c in CASES:
            if c.key in a.case:
                args=case_args(a,c,a.out/c.key)
                print(c.key,shlex.join(b.server_command(args)))
        return 0
    a.out.mkdir(parents=True,exist_ok=False)
    records=[];states=[]
    for case in CASES:
        if case.key not in a.case:continue
        args=case_args(a,case,a.out/case.key)
        b.validate(args)
        checkpoint=b.checkpoint_metadata(args)  # both servers pinned to same revision
        (a.out/case.key).mkdir()
        write(a.out/case.key/'profile_manifest.json',dict(case=case.key,checkpoint=checkpoint,
              server_command=b.server_command(args),every=a.every,bf16_stock_precision=args.bf16_stock_precision,model_graph_breakdown=a.model_graph_breakdown,profile_concurrency=measured_concurrency(a),initialized_stock_only=a.initialized_stock_only,late_head_init=a.late_head_init,nccl_group_only=a.nccl_group_only,nccl_graph_only=a.nccl_graph_only,release_initialized_stock=a.release_initialized_stock,explicit_dense_lt=a.explicit_dense_lt,dense_topk_triton=a.dense_topk_triton,startup_cut=a.startup_cut,git_revision=b.capture_command(['git','rev-parse','HEAD'])))
        for mode in profile_modes(a):
            folder=a.out/case.key/mode;folder.mkdir(parents=True)
            (folder/'phase.txt').write_text('idle')
            error=None
            try:
                print(f'[decode profile] {case.key} {mode}',flush=True)
                options={'stage_profile_model_graph':True} if a.model_graph_breakdown else {}
                if mode.startswith('cut_'):
                    options['stage_profile_initialized_stock']=True
                    options['stage_profile_startup_cut']=mode[4:]
                if mode in ('initialized_stock','released_stock'):options['stage_profile_initialized_stock']=True
                if mode=='released_stock':options['stage_profile_released_stock']=True
                if mode=='nccl_group_only':options['stage_profile_nccl_group']=True
                if mode=='nccl_graph_only':options['stage_profile_nccl_graph']=True
                runtime_mode='lighthead' if mode.startswith('cut_') or mode in ('initialized_stock','released_stock') else 'stock' if mode in ('nccl_group_only','nccl_graph_only') else mode
                with b.server(args,runtime_mode,folder/'server.log',stage_profile_dir=folder,stage_profile_every=a.every,**options):
                    for c in measured_concurrency(a):
                        (folder/'phase.txt').write_text(f'C{c}')
                        b.run_client(args,c,folder/f'c{c}.log')
                        (folder/'phase.txt').write_text('idle')
                rows=paired_rows(folder,case.tp)
                if not rows:raise RuntimeError('no paired rank samples; inspect server.log')
                records.extend(dict(case=case.key,mode=mode,**r) for r in aggregate(rows))
            except (RuntimeError,OSError,ValueError) as e:
                error=str(e);print(f'[decode profile] {error}',flush=True)
            log=folder/'server.log'
            evidence=b.device_fallback_evidence(log.read_text(errors='replace')) if mode=='lighthead' and log.is_file() else None
            if mode=='lighthead' and not (evidence and evidence.get('ready_shapes') and evidence.get('replay')):
                error=error or 'device replay not observed; see server.log'
            if mode in ('initialized_stock','released_stock'):
                import re
                log_text=log.read_text(errors='replace') if log.is_file() else ''
                ranks={int(r) for r in re.findall(r'TP2 initialized Stock rank=(\d+) ready M=\[[0-9][^\]]*\]; Native sampler only',log_text)}
                if ranks!=set(range(case.tp)) or 'TP2 device fallback replay M=' in log_text:
                    error=error or 'initialized Stock route not established on all ranks; inspect server.log'
            if mode=='released_stock':
                import re
                log_text=log.read_text(errors='replace') if log.is_file() else ''
                ranks={int(r) for r in re.findall(r'TP2 released Stock rank=(\d+) ready M=\[[0-9][^\]]*\];',log_text)}
                if ranks!=set(range(case.tp)):
                    error=error or 'LH resource release not established on all ranks; inspect server.log'
            if mode=='nccl_graph_only':
                import re
                log_text=log.read_text(errors='replace') if log.is_file() else ''
                witness={int(r):int(n) for r,n in re.findall(r'TP2 NCCL graph control rank=(\d+) ready graphs=(\d+); Stock sampler only',log_text)}
                if set(witness)!=set(range(case.tp)) or min(witness.values(),default=0)<=0 or len(set(witness.values()))!=1 or 'TP2 device fallback replay M=' in log_text:
                    error=error or 'NCCL graph control not established on all ranks; inspect server.log'
            if mode=='nccl_group_only':
                import re
                log_text=log.read_text(errors='replace') if log.is_file() else ''
                ranks={int(r) for r in re.findall(r'TP2 NCCL group control rank=(\d+) ready; Stock sampler only',log_text)}
                if ranks!=set(range(case.tp)) or 'TP2 device fallback replay M=' in log_text:
                    error=error or 'NCCL group control not established on all ranks; inspect server.log'
            if mode.startswith('cut_'):
                import re
                stage=mode[4:]
                log_text=log.read_text(errors='replace') if log.is_file() else ''
                reached={int(rank) for rank,_ in re.findall(r'TP2 startup cut rank=(\d+) reached='+stage+r' M=\[([^\]]*)\];',log_text)}
                active={int(r) for r in re.findall(r'TP2 startup cut rank=(\d+) active='+stage+r'; Native sampler only',log_text)}
                if reached!=set(range(case.tp)) or active!=set(range(case.tp)) or 'TP2 device fallback replay M=' in log_text:
                    error=error or 'requested startup cut not established on all ranks; inspect server.log'
                if stage in ('single_replay_local','single_replay_no_if','single_replay_empty_if','single_replay_keep_tiled','single_replay_keep_dense','single_replay_keep_sampler','single_replay_keep_dense_gemm','single_replay_keep_dense_post','single_replay_keep_dense_no_topk','single_replay_side'):
                    local=str(stage!='single_replay_side')
                    probes=re.findall(r'TP2 replay control rank=(\d+) M=(\d+) stage='+stage+r'; local='+local,log_text)
                    if {int(rank) for rank,_ in probes}!=set(range(case.tp)) or len(probes)!=case.tp or len({m for _,m in probes})!=1:
                        error=error or 'single replay isolation not established on all ranks; inspect server.log'
                if stage in ('single_replay_no_if','single_replay_empty_if','single_replay_keep_tiled','single_replay_keep_dense','single_replay_keep_sampler','single_replay_keep_dense_gemm','single_replay_keep_dense_post','single_replay_keep_dense_no_topk'):
                    cond_mode={'single_replay_no_if':'omit','single_replay_empty_if':'empty'}.get(stage,stage.removeprefix('single_replay_'))
                    checks=re.findall(r'TP2 conditional control rank=(\d+) M=(\d+) mode='+cond_mode+r' predicates=([1-9]\d*) all_false=True retained='+(r'([1-9]\d*)' if cond_mode.startswith('keep_') else '(0)'),log_text)
                    if {int(rank) for rank,_,_,_ in checks}!=set(range(case.tp)) or len(checks)!=case.tp or len({(m,n,r) for _,m,n,r in checks})!=1:
                        error=error or 'conditional control not established on all ranks; inspect server.log'
            if a.dense_topk_triton and mode not in ('stock','nccl_graph_only','nccl_group_only','cut_metadata'):
                import re
                log_text=log.read_text(errors='replace') if log.is_file() else ''
                ranks={int(r) for r in re.findall(r'TP2 Triton dense Top-k rank=(\d+) qualified',log_text)}
                if ranks!=set(range(case.tp)):error=error or 'Triton dense Top-k qualification not established on all ranks'
            if a.explicit_dense_lt and not mode.startswith('cut_') and mode not in ('stock','nccl_graph_only','nccl_group_only'):
                import re
                log_text=log.read_text(errors='replace') if log.is_file() else ''
                ranks={int(r) for r in re.findall(r'TP2 explicit dense device rank=(\d+) M=\d+ backend=lt',log_text)}
                if ranks!=set(range(case.tp)):
                    error=error or 'explicit dense Lt not established on all ranks; inspect server.log'
            if a.late_head_init and mode!='stock' and not mode.startswith('cut_'):
                import re
                log_text=log.read_text(errors='replace') if log.is_file() else ''
                ranks=b.late_init_ranks(log_text)
                if ranks!=set(range(case.tp)):
                    error=error or 'late init not established on all ranks; inspect server.log'
            partial_release=(mode=='released_stock' and 'release_status=partial' in log.read_text(errors='replace')) if log.is_file() else False
            states.append(dict(case=case.key,mode=mode,error=error,device_evidence=evidence,partial_release=partial_release))
            summarize(a,records,states)
    print((a.out/'decode_stages.md').read_text(),flush=True)
    return int(any(s['error'] for s in states))


if __name__=='__main__':raise SystemExit(main())
