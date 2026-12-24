"""Verify reference-compatible token sampling on the same live hidden states.

Only one Transformer trajectory per workload. A cloned selected hidden-state
batch is used by the full Native reference, in the very same sample call as
LightHead. No paired independent generation is used for the accuracy verdict.
This diagnostic intentionally produces no throughput measurement.
"""
import argparse
from pathlib import Path
import subprocess
import sys

from lighthead.utils.common import read, write, csvwrite
from lighthead.integration.bootstrap import rn_assumptions_accepted
from .divergence import load_trace
from .serving_eval import parser as evaluation_parser,resolve_benchmark_defaults,resolve_checkpoint_dtype


def requests_for(settings, tokens):
    """Check workload/sequence lengths and uniqueness before joining trace rows."""
    a = settings
    c = int(a['concurrency'])
    bank = read(a['workload'])['prompts']
    if len(bank) != (int(a['waves']) + 1) * c or len(tokens) != int(a['waves']) * c:
        raise ValueError('workload / measured sequence count mismatch')
    req = [dict(seed=int(a['seed']) + i, prompt=p) for i, p in enumerate(bank) if i >= c]
    lens = [max(1, (j+1)*a['output_len']//c) if a['staggered'] else a['output_len'] for j in range(c)]
    if any(not r['prompt'] or not isinstance(ids, list) or len(ids) != lens[i % c]
           or any(type(t) is not int for t in ids) for i, (r, ids) in enumerate(zip(req, tokens))):
        raise ValueError('missing or invalid generated tokens')
    return req


def summarize(folder, c, repeat):
    folder = Path(folder)
    cfg = read(folder/'config.json'); a = cfg['settings']; tp = a['tp']
    if cfg.get('mode') != 'speed' or cfg.get('trace') is not True or cfg.get('shadow') is not True:
        raise ValueError('same-state Speed + Native reference trace required')
    z = read(folder/'result.json'); tokens = read(folder/'tokens.json'); req = requests_for(a, tokens)
    total = sum(map(len, tokens))
    if z.get('complete') is not True or z.get('diagnostic_only') is not True or z.get('profile') or z.get('mode') != 'speed' or total != z['tokens'] or not total:
        raise ValueError('invalid diagnostic result')
    if a['concurrency'] != c or tp not in (1, 2):
        raise ValueError('invalid diagnostic geometry')
    stats = []; traces = []
    for rank in range(tp):
        seen, st = load_trace(folder/f'trace_rank{rank}.jsonl', req, tokens)
        traces.append(seen); stats.append(dict(c=c, repeat=repeat, rank=rank, **st))
    complete = all(s['complete'] and s['observed'] == total and s['expected'] == total
                   and s['shadow_checked'] == total and s['same_input_checked'] == total
                   and not s['same_input_bad'] for s in stats)
    # Count each generated position once, even when both TP ranks check it.
    # A rank mismatch cannot be hidden by the other rank passing.
    checked = matched = seq_checked = seq_matched = rank_bad = 0
    diffs = []
    for i, (r, ids) in enumerate(zip(req, tokens)):
        all_checked = all_match = True
        for j, token in enumerate(ids):
            key = (r['seed'], len(r['prompt'])-1+j)
            rows = [t.get(key) for t in traces]
            if not all(p is not None and 'native_token' in p and p.get('same_input_verified') is True for p in rows):
                all_checked = all_match = False
                continue
            checked += 1
            # For TP2 both copies of the sampled token must agree with the API
            # output and with their independent reference. Each rank uses its
            # own exact input snapshot for the distributed full-head call.
            actual = [p['token'] for p in rows]; native = [p['native_token'] for p in rows]
            rank_bad += int(len(set(actual)) != 1 or len(set(native)) != 1)
            good = all(x == token for x in actual + native)
            if good: matched += 1
            else:
                all_match = False
                diffs.append(dict(c=c, repeat=repeat, sequence=i, seed=r['seed'], position=j,
                                  m=rows[0]['m'], output_token=token, lighthead_tokens=actual,
                                  native_tokens=native))
        seq_checked += int(all_checked); seq_matched += int(all_match and all_checked)
    # Concurrency describes requests, not the actual logits batch M. Even
    # fixed-length workloads may be split by the scheduler (e.g. 64 -> 24+40).
    # Require compact execution on every observed output-row shape, not on
    # hypothetical shapes which the scheduler never produced.
    observed_ms = sorted({row['m'] for trace in traces for row in trace.values()})
    missing_ms = []
    for m in observed_ms:
        coverage = z['coverage'].get(str(m), {})
        if coverage.get('fast_rows', coverage.get('compact_fast', 0)) <= 0:
            missing_ms.append(m)
    accounting_bad = sum(s['accounting_bad'] + s['api_bad'] + s['input_bad'] for s in stats)
    mismatch = bool(diffs or rank_bad or any(s['shadow_bad'] or s['accounting_bad'] or s['api_bad'] or s['input_bad'] for s in stats))
    complete = complete and checked == total and not missing_ms and z['compact_fast_tokens'] > 0
    optimization_status={}
    highm=a.get('verify_highm')
    if a.get('verify_serving_optimizations') or highm:
        o=z.get('serving_optimizations',{})
        cert=o.get('initial_token_certificate',{})
        exercised=[int(m) for m,v in cert.items() if v.get('early_exit') and v.get('tile')==256 and v.get('proven',0)>0 and v.get('skipped_candidates',0)>0]
        if highm:
            # Refuse to count a stock fallback or a disabled capture option
            # as successful experimental coverage.
            selected=set(o.get('refine_balance_ms',[]))
            last=o.get('refine_balance_last',{})
            balanced=[m for m in exercised if m in selected and last.get(str(m),{}).get('jobs',0)>0]
            middle=[m for m in exercised if cert[str(m)].get('mid_proven',0)>0]
            qualified=[m for m in exercised
                       if (highm not in ('balance','both') or m in balanced)
                       and (highm not in ('mid','both') or m in middle)]
            optimization_status.update(highm_mode=highm,balanced_shapes=';'.join(map(str,sorted(balanced))),
                balance_last_jobs=sum(last[str(m)]['jobs'] for m in balanced),
                mid_proven_rows=sum(cert[str(m)].get('mid_proven',0) for m in middle),
                mid_skipped_candidates=sum(cert[str(m)].get('mid_skipped_candidates',0) for m in middle))
        else:
            qualified=[m for m in exercised if m in o.get('direct_skip_compact_sampler_ms',[]) and o.get('directed_seed_tile_requested',{}).get(str(m),1)>1]
        proof_rows=sum(cert[str(m)]['proven'] for m in qualified)
        optimization_status.update(dynamic_sampling=bool(o.get('dynamic_sampling')),experimental_shapes=';'.join(map(str,sorted(qualified))),early_proven_rows=proof_rows)
        complete=complete and optimization_status['dynamic_sampling'] and bool(qualified)
        mismatch=mismatch or any(v.get('token_mismatch',0) or v.get('mid_token_mismatch',0) for v in cert.values())
    status = 'MISMATCH' if mismatch else 'PASS' if complete else 'INCOMPLETE'
    result = dict(c=c, tp=tp, repeat=repeat, status=status, same_input_verified=checked == total and all(s['same_input_checked']==total and not s['same_input_bad'] for s in stats),
                  expected_tokens=total, checked_tokens=checked, matching_tokens=matched,
                  mismatched_tokens=checked-matched, token_match_pct=100*matched/checked if checked else None,
                  exact_sequences=seq_matched, checked_sequences=seq_checked, total_sequences=len(tokens),
                  compact_fast_tokens=z['compact_fast_tokens'], attempted_tokens=z['attempted_tokens'],
                  missing_fast_ms=';'.join(map(str, missing_ms)), rank_disagreements=rank_bad,
                  accounting_or_api_bad=accounting_bad)
    result.update(optimization_status)
    result['rescore_backend']=z.get('rescore_backend','lt')
    if tp==1:result['tp1_rescore_mode']=z.get('tp1_rescore_mode','native')
    result['workspace']=z.get('workspace','private')
    result['graph_memory']=z.get('graph_memory','legacy')
    result['lighthead_mode']=z.get('lighthead_mode','performance')
    if a.get('audit_head'):
        if z.get('head_audited_tokens')!=z['attempted_tokens'] or z.get('head_audit_bad')!=0 or not z['attempted_tokens']:
            raise ValueError('full head audit not completed')
        result.update(head_audited_tokens=z['head_audited_tokens'],head_audit_bad=z['head_audit_bad'])
    return result, stats, diffs


def write_report(out, summary, coverage, diffs, complete):
    if summary:
        csvwrite(out/'accuracy.csv', summary); csvwrite(out/'trace_coverage.csv', coverage)
    write(out/'accuracy.json', dict(complete=complete, passed=complete and bool(summary) and all(r['status']=='PASS' for r in summary), rows=summary, coverage=coverage, mismatches=diffs,
         note='Same live hidden-state and supported seeded sampling context; reference token sequences follow the actual LightHead trajectory. Not independent E2E generation or a proof for all inputs. No throughput measurement.'))


def status_code(summary):
    if not summary or any(r['status']=='INCOMPLETE' for r in summary): return 3
    if any(r['status']=='MISMATCH' for r in summary): return 2
    return 0


def resummarize(out):
    """Rebuild reports from completed trace files; no GPU or generation."""
    out = Path(out).resolve()
    manifest = read(out/'manifest.json')
    if (manifest.get('complete') is not True or manifest.get('diagnostic_only') is not True
            or manifest.get('verification') != 'same_state_native' or not manifest.get('jobs')):
        raise ValueError('complete same-state diagnostic run required')
    summary=[]; coverage=[]; diffs=[]
    for job in manifest['jobs']:
        if job.get('returncode') != 0 or job.get('mode') != 'speed':
            raise ValueError('invalid or failed same-state diagnostic job')
        folder=(out/job['path']).resolve()
        if not folder.is_relative_to(out):
            raise ValueError('invalid diagnostic job path')
        row, stats, failures=summarize(folder, job['c'], job['repeat'])
        summary.append(row); coverage.extend(stats); diffs.extend(failures)
    # Do not replace the reports until every original trace was checked.
    write_report(out, summary, coverage, diffs, True)
    for row in summary:
        print(f"C={row['c']} TP={row['tp']} repeat={row['repeat']} {row['status']} | Native token match: {row['matching_tokens']}/{row['expected_tokens']} | fast tokens: {row['compact_fast_tokens']}", flush=True)
    return status_code(summary)


def execute(out, workloads, repeats):
    out = Path(out).resolve(); out.mkdir(parents=True, exist_ok=False)
    jobs=[]; summary=[]; coverage=[]; diffs=[]
    def save(complete=False):
        write(out/'manifest.json', dict(complete=complete, diagnostic_only=True, verification='same_state_native', jobs=jobs))
        write_report(out, summary, coverage, diffs, complete)
    save()
    for settings, bank in workloads:
        c = settings['concurrency']; root=out/f'c{c}'; root.mkdir()
        f=root/'workload.json'; write(f, bank)
        settings=dict(settings, workload=str(f), tp_profile=False)
        for repeat in range(1, repeats+1):
            folder=root/f'speed{repeat}'; folder.mkdir(); config=folder/'config.json'
            write(config, dict(root=str(folder), settings=settings, mode='speed', trace=True, shadow=True))
            with (folder/'worker.log').open('w') as log:
                r=subprocess.run([sys.executable, '-u', '-m', 'lighthead.research.serving_eval', '--worker', str(config)], stdout=log, stderr=subprocess.STDOUT)
            jobs.append(dict(c=c, mode='speed', repeat=repeat, path=str(folder.relative_to(out)), returncode=r.returncode)); save()
            if r.returncode:
                raise RuntimeError(f'same-state verification worker failed: {folder}/worker.log')
            row, stats, failures=summarize(folder, c, repeat)
            summary.append(row); coverage.extend(stats); diffs.extend(failures); save()
            print(f"C={c} TP={settings['tp']} repeat={repeat} {row['status']} "
                  f"same input: {row['same_input_verified']} | Native token match: {row['matching_tokens']}/{row['expected_tokens']} "
                  f"| exact sequences: {row['exact_sequences']}/{row['total_sequences']} | fast tokens: {row['compact_fast_tokens']}", flush=True)
    save(True)
    return status_code(summary)


def source_workloads(base, batch_sizes):
    base=Path(base).resolve(); manifest=read(base/'manifest.json')
    if manifest.get('complete') is not True: raise ValueError('complete source benchmark required')
    if manifest.get('diagnostic_only'): raise ValueError('use a speed benchmark as source, not a diagnostic trace')
    cs=sorted(set(batch_sizes or [j['c'] for j in manifest['jobs']]))
    if not cs: raise ValueError('empty workload')
    for c in cs:
        jobs=[j for j in manifest['jobs'] if j['c']==c and j['mode']=='stock' and j['repeat']==1]
        if len(jobs)!=1: raise ValueError(f'C={c} missing/ambiguous source workload')
        a=read(base/jobs[0]['path']/'config.json')['settings']
        if a.get('rescore_backend','lt') not in (None,'lt') or a.get('benchmark_mode','speed')!='speed':
            raise ValueError('source uses a removed diagnostic; use a current speed benchmark')
        if a['concurrency']!=c or not 1<=c<=a['max_m']<=64: raise ValueError('source M outside verification range')
        yield a, read(a['workload'])


def direct_workloads(a):
    from lighthead.integration.vllm.workload import bank_tokens
    from lighthead.integration.vllm.contract import resolve_evaluation_model
    resolve_benchmark_defaults(a)
    a.model,config=resolve_evaluation_model(a.model,performance=a.lighthead_mode=='performance' and not getattr(a,'audit_head',False))
    if a.tp2_assets:a.tp2_assets=a.tp2_assets.resolve()
    resolve_checkpoint_dtype(a,config)
    for c in sorted(set(a.batch_sizes)):
        settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
        settings.update(concurrency=c, staggered=not a.fixed_m)
        yield settings, dict(prompts=bank_tokens(a,config,(a.waves+1)*c),seed=a.seed)


def main(argv=None):
    argv=sys.argv[1:] if argv is None else argv
    if any(x=='--summarize-run' or x.startswith('--summarize-run=') for x in argv):
        p=argparse.ArgumentParser(description='Rebuild same-state accuracy reports from a completed trace run without GPUs')
        p.add_argument('--summarize-run',type=Path,required=True)
        return resummarize(p.parse_args(argv).summarize_run)
    replay=any(x=='--from-run' or x.startswith('--from-run=') for x in argv)
    if replay:
        p=argparse.ArgumentParser(description='Re-run an existing benchmark workload on GPUs with same-state Native comparison (not an offline token comparison)')
        p.add_argument('--from-run',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
        p.add_argument('--batch-sizes',type=int,nargs='+'); p.add_argument('--speed-repeats',type=int,default=1); p.add_argument('--assume-rn',action='store_true'); p.add_argument('--audit-head',action='store_true',help='Additionally audit accelerated Head internals (TP1)')
        p.add_argument('--workspace',choices=['private','shared'],default=None,help='Override workspace mode; default inherits source benchmark')
        p.add_argument('--graph-memory',choices=['legacy','compact'],default=None,help='Override graph memory; default inherits source benchmark')
        p.add_argument('--lighthead-mode',choices=['performance','strict'],default=None,help='Override source execution mode; --audit-head always uses strict')
        a=p.parse_args(argv)
        workloads=source_workloads(a.from_run,a.batch_sizes)
        if a.audit_head or a.workspace is not None or a.lighthead_mode is not None or a.graph_memory is not None:
            overrides={}
            if a.audit_head:overrides['audit_head']=True
            if a.workspace is not None:overrides['workspace']=a.workspace
            if a.lighthead_mode is not None:overrides['lighthead_mode']=a.lighthead_mode
            if a.graph_memory is not None:overrides['graph_memory']=a.graph_memory
            elif a.audit_head or a.lighthead_mode=='strict':overrides['graph_memory']='legacy'
            workloads=((dict(settings,**overrides),bank) for settings,bank in workloads)
    else:
        p=evaluation_parser(False,same_state=True); a=p.parse_args(argv)
        if a.model is None or a.out is None:p.error('--model and --out required')
        resolve_benchmark_defaults(a)
        if not (all(1<=c<=a.max_m<=64 for c in a.batch_sizes) and 1<=a.sample_k<=a.seed_count<=256 and a.seed_count*a.max_m<=2048 and 0<a.top_p<=1 and 0<a.temperature<float('inf') and min(a.waves,a.input_len,a.output_len,a.warmup_output_len)>0 and (a.max_model_len is None or a.max_model_len>=a.input_len+max(a.output_len,a.warmup_output_len))):p.error('invalid settings')
        if a.dtype=='bfloat16' and ((a.tp==2 and (not a.tp2_query_fallback or a.tp2_seed_mode!='native')) or not 2.**-20<=a.temperature<=2.**20):p.error('experimental BF16 requires Lt, bounded temperature and (for TP2) query fallback with native seed')
        if a.head_shapes is not None and (any(not 1<=m<=a.max_m for m in a.head_shapes) or not set(a.batch_sizes)<=set(a.head_shapes)):p.error('head shapes must include each tested concurrency and fit max-m')
        if a.head_shapes is None and a.max_m>16:
            from lighthead.integration.shape_policy import shapes,padding_enabled
            a.head_shapes=sorted(set(shapes(a.max_m,padding=padding_enabled(a.lighthead_mode,a.tp,audit=a.audit_head)))|set(a.batch_sizes))
        if a.tp!=1 and a.audit_head:p.error('Detailed head audit requires --tp 1')
        if (a.verify_serving_optimizations or a.verify_highm) and (a.tp!=1 or a.dtype!='half' or a.audit_head or a.lighthead_mode!='performance' or min(a.batch_sizes)<16):
            p.error('serving optimization verification requires TP1 --dtype half, performance, C>=16, no --audit-head')
        if a.tp!=2 and (a.tp2_assets or a.tp2_capacity or a.tp2_capacity_policy!='reference'):p.error('TP2 options require --tp 2')
        if a.tp2_assets and not (a.tp2_assets/'manifest.json').is_file():p.error('missing rank assets manifest')
        if a.tp2_capacity and a.tp2_capacity<max(a.sample_k,max(a.batch_sizes)*a.seed_count):p.error('TP2 capacity too small for seed union')
        from lighthead.native.lt_backend.workspace import resolve_workspace,resolve_graph_memory
        try:
            a.workspace=resolve_workspace(a.workspace,a.tp)
            a.graph_memory=resolve_graph_memory(a.graph_memory,a.tp,'strict' if a.audit_head else a.lighthead_mode)
        except ValueError as exc:p.error(str(exc))
        workloads=direct_workloads(a)
    if a.speed_repeats<1:p.error('positive --speed-repeats required')
    if not(a.assume_rn or rn_assumptions_accepted()):
        # Running an ordinary same-state verification explicitly opts in.
        def check_strict(items):
            for settings,bank in items:
                if settings.get('audit_head') or settings.get('lighthead_mode')=='strict':
                    raise ValueError('strict mode requires --assume-rn or USE_LIGHTHEAD=1')
                yield settings,bank
        workloads=check_strict(workloads)
    return execute(a.out,workloads,a.speed_repeats)

