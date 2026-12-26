"""Sequential four-route regression benchmark for Qwen3.5-9B.

Timed runs keep diagnostics off. Natural ordinary route audits and speculative
same-state shadow are separate runs. An older checkout can be selected without
switching, reinstalling, or overwriting the active checkout.
"""
from __future__ import annotations
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
from . import server_matrix as matrix
from .route_coverage import report
from lighthead.utils.common import read,write,csvwrite

CASES=tuple(c for c in matrix.cases() if c.model==matrix.QWEN35)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--checkout',type=Path,default=matrix.REPO)
    p.add_argument('--reuse-stock-root',type=Path,help='Completed server matrix with matching Stock results')
    p.add_argument('--compare',type=Path,help='Previous four-route run (identical settings)')
    p.add_argument('--case',choices=[c.key for c in CASES],nargs='+',default=[c.key for c in CASES])
    p.add_argument('--devices',default='0,1')
    p.add_argument('--platform',default='auto',help='Recorded GPU platform (default: detect selected devices)')
    p.add_argument('--concurrency',nargs='+',type=int,default=[1,8,16,32])
    p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--num-prompts',type=int,default=128)
    p.add_argument('--output-len',type=int,default=256)
    p.add_argument('--warmups',type=int,default=8)
    p.add_argument('--input-dataset',type=Path,default=Path('spec_bench.jsonl'))
    p.add_argument('--port',type=int,default=8000)
    p.add_argument('--startup-timeout',type=float,default=3600)
    p.add_argument('--client-timeout',type=float,default=1800)
    p.add_argument('--audit-only',action='store_true',help='No timed comparison: coverage (plain) and same-state shadow (Spec)')
    p.add_argument('--dry-run',action='store_true')
    p.set_defaults(spec_sparse_union=True,skip_witness=False)
    return p


def stock_run(root,key):
    mp=root/'matrix_manifest.json'
    if mp.is_file():
        entry=read(mp).get('results',{}).get(key,{})
        if entry.get('completed_path'):
            return (root/entry['completed_path']).resolve()
    for p in sorted((root/key).glob('attempt-*'),reverse=True):
        if (p/'manifest.json').is_file() and read(p/'manifest.json').get('complete'):
            return p.resolve()
    raise ValueError(f'no completed matching Stock source for {key} in {root}')


def command(a,case,out):
    cmd=matrix.command(a,case,out)
    cmd[1]=str(a.checkout.resolve()/'scripts/benchmark_serving.py')
    if case.tp==2:
        cmd+=['--tp2-spec-device-fallback','--tp2-spec-global-cutoff'] if case.draft else ['--tp2-device-fallback']
    if a.audit_only:
        cmd+=['--spec-shadow'] if case.draft else ['--coverage-audit']
    elif a.reuse_stock_root:
        cmd+=['--reuse-stock',str(stock_run(a.reuse_stock_root,case.key))]
    return cmd


def compatible(old,new):
    # The actual server, installed libraries, workload and all
    # LightHead/Stock flags must match; revision of the served code may differ.
    for k in ('server_command','checkpoint','dataset_sha256','vllm_version','torch_version',
              'gpu_topology','timed_server_environment'):
        if old.get(k)!=new.get(k):return k
    ignored={'out','reuse_stock','repeats','startup_timeout','client_timeout','coverage_audit'}
    x,y=({k:v for k,v in m['settings'].items() if k not in ignored} for m in (old,new))
    if x!=y:return 'settings'
    return None


def summarize(out,a):
    rows=[];coverage=[];shadows=[]
    for key in a.case:
        folder=out/key;mp=folder/'manifest.json'
        if not mp.is_file():continue
        man=read(mp)
        actual=next(c for c in CASES if c.key==key)
        log=folder/'lighthead/server.log'
        if log.is_file():
            d=folder/'lighthead/route_diagnostics.json'
            cov=report(log.read_text(errors='replace'),actual.tp,bool(actual.draft),read(d) if d.is_file() else None)
            for r in cov:coverage.append(dict(case=key,**r))
        if (folder/'shadow_accuracy.json').is_file():
            shadows.append(dict(case=key,**read(folder/'shadow_accuracy.json')))
        if not man.get('complete') or not (folder/'summary.csv').is_file():continue
        baseline={};problem=None
        if a.compare:
            ref=a.compare/key
            try:
                other=read(ref/'manifest.json')
                problem=compatible(other,man) if other.get('complete') else 'incomplete baseline'
                if not problem:
                    with (ref/'summary.csv').open() as f:baseline={int(r['c']):float(r['lighthead_tok_s']) for r in csv.DictReader(f)}
            except (OSError,ValueError,KeyError):problem='missing/invalid baseline'
        with (folder/'summary.csv').open() as f:
            for r in csv.DictReader(f):
                c=int(r['c']);lh=float(r['lighthead_tok_s']);base=baseline.get(c)
                rows.append(dict(case=key,c=c,stock=float(r['stock_tok_s']),lighthead=lh,
                    stock_gain_pct=float(r['gain_pct']),baseline_lighthead=base,
                    refactor_gain_pct=100*(lh/base-1) if base else None,comparison_issue=problem or '',
                    acceleration_status=r['acceleration_status'],stock_sampler=r['stock_sampler'],
                    git_revision=man.get('git_revision')))
    write(out/'route_coverage.json',coverage)
    if shadows:write(out/'shadow_accuracy.json',shadows)
    def value(x):return '—' if x is None else str(x)
    def pct(x):return '—' if x is None else f'{x:.2f}%'
    cov_lines=['| Case | Role | Scope | Rows | Compact | Rescue | Stock | Direct | Device replay |',
               '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in coverage:
        cov_lines.append('| '+' | '.join([r['case'],r['role'],r['scope'],value(r['observed_rows']),
            value(r['compact_rows']),value(r['rescue_rows']),value(r['stock_rows']),
            value(r['direct_rows']),pct(r['device_pct'])])+' |')
    cov_lines+=['','Scope and denominators differ; see JSON for dense rescue, native packet, bypass and shape details.']
    if shadows:
        cov_lines+=['','Same-state audits (forced diagnostic fallback is included):']
        for s in shadows:cov_lines.append(f"- {s['case']}: {'PASS' if s.get('passed') else 'FAIL'}, checked rows={s.get('checked_rows')}, draft checked rows={s.get('draft_checked_rows','—')}")
    (out/'coverage_summary.md').write_text('\n'.join(cov_lines)+'\n')
    if rows:csvwrite(out/'regression_summary.csv',rows)
    # Show unavailable evidence honestly rather than treating zero observed as zero fallback.
    lines=['| Case | C | Stock | LightHead | Stock gain | Previous LH | Refactor gain | Status |',
           '|---|---:|---:|---:|---:|---:|---:|---|']
    for r in rows:
        prev=f"{r['baseline_lighthead']:.2f}" if r['baseline_lighthead'] is not None else '—'
        gain=f"{r['refactor_gain_pct']:+.2f}%" if r['refactor_gain_pct'] is not None else '—'
        lines.append(f"| {r['case']} | {r['c']} | {r['stock']:.2f} | {r['lighthead']:.2f} | {r['stock_gain_pct']:+.2f}% | {prev} | {gain} | {r['comparison_issue'] or r['acceleration_status']} |")
    lines+=['','Coverage scopes are sampled and may differ. See route_coverage.json; null is not zero.']
    (out/'regression_summary.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)


def main(argv=None):
    a=parser().parse_args(argv);matrix.validate(argparse.Namespace(**vars(a),retries=0))
    a.out=a.out.resolve();a.checkout=a.checkout.resolve();a.input_dataset=a.input_dataset.resolve()
    if a.audit_only and (a.compare or a.reuse_stock_root):raise ValueError('audit-only is not a throughput comparison')
    if not (a.checkout/'scripts/benchmark_serving.py').is_file():raise ValueError('--checkout has no benchmark_serving.py')
    env=dict(os.environ)
    env['PYTHONPATH']=str(a.checkout)+os.pathsep+env.get('PYTHONPATH','')
    cases=[c for c in CASES if c.key in a.case]
    if a.dry_run:
        import shlex
        for c in cases:print(shlex.join(command(a,c,a.out/c.key)))
        return 0
    if not a.input_dataset.is_file():raise ValueError('missing Spec-Bench dataset')
    a.out.mkdir(parents=True,exist_ok=False)
    failed=[]
    # Never change the active checkout or kill unrelated servers. Each child
    # controls only the server process it starts.
    for c in cases:
        print(f'[regression] {c.key}',flush=True)
        try:
            cmd=command(a,c,a.out/c.key)
            result=subprocess.run(cmd,cwd=a.checkout,env=env)
            if result.returncode:failed.append(c.key)
        except (OSError,ValueError) as e:
            failed.append(c.key)
            print(f'[regression] {c.key}: {e}',flush=True)
        summarize(a.out,a)
    write(a.out/'regression_status.json',dict(failed=failed,complete=not failed,audit_only=a.audit_only))
    return int(bool(failed))
