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
    p.add_argument('--every',type=int,default=8,help='Sample one out of every N pure decode steps')
    p.add_argument('--min-samples',type=int,default=5)
    return p


def case_args(a,c,out):
    if c.key=="qwen4_35b_plain_tp2" and a.qwen4_model!=c.model:
        from dataclasses import replace
        c=replace(c,model=a.qwen4_model)
    cmd=matrix.command(a,c,out)
    return b.parser().parse_args(cmd[2:]+['--tp2-device-fallback']+(['--bf16-stock-precision'] if getattr(a,'bf16_stock_precision',False) else []))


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
        answer.append(dict(c=c,m=m,samples=len(rs),total_us=total,
            model_other_us=mean('model_other_us'),inter_call_gap_us=mean('inter_call_gap_us'),
            head_sample_us=sample,head_sample_pct=100*sample/total,
            stock_head_us=head,stock_sample_other_us=sample-head if head is not None else None,
            theoretical_speedup_pct=100*(total/(total-sample)-1) if total>sample else None))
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
        for c in a.concurrency:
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
    for state in states:
        if state['mode']=='lighthead':
            ev=state.get('device_evidence') or {}
            n=ev.get('total_rows',0)
            rate=f"{100*ev.get('replayed_rows',0)/n:.2f}%" if n else "unobserved"
            lines.append(f"- {state['case']}: device replay {rate}; {state['error'] or 'profile collected'}")
    (a.out/'decode_stages.md').write_text('\n'.join(lines)+'\n')


def main(argv=None):
    a=parser().parse_args(argv);matrix.validate(a)
    if a.every<1 or a.min_samples<1:raise ValueError('positive sampling interval and minimum samples required')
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
              server_command=b.server_command(args),every=a.every,bf16_stock_precision=args.bf16_stock_precision,git_revision=b.capture_command(['git','rev-parse','HEAD'])))
        for mode in ('stock','lighthead'):
            folder=a.out/case.key/mode;folder.mkdir(parents=True)
            (folder/'phase.txt').write_text('idle')
            error=None
            try:
                print(f'[decode profile] {case.key} {mode}',flush=True)
                with b.server(args,mode,folder/'server.log',stage_profile_dir=folder,stage_profile_every=a.every):
                    for c in a.concurrency:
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
            states.append(dict(case=case.key,mode=mode,error=error,device_evidence=evidence))
            summarize(a,records,states)
    print((a.out/'decode_stages.md').read_text(),flush=True)
    return int(any(s['error'] for s in states))


if __name__=='__main__':raise SystemExit(main())
