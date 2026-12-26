"""Untimed four-route correctness and natural fast-path evidence.
No Stock benchmark or performance-path switch. Reuse existing timed Spec
coverage separately from forced shadow coverage.
"""
from __future__ import annotations
import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path
from . import refactor_benchmark as reg
from . import server_matrix as matrix
from lighthead.utils.common import read, write, sha


def parser():
    p=reg.parser()
    p.description=__doc__
    p.set_defaults(audit_only=True, concurrency=[8,32], num_prompts=64, output_len=256)
    p.add_argument('--timed-root',type=Path,required=True,help='Completed timed four-route run; natural Spec coverage source')
    p.add_argument('--plain-waves',type=int,default=2)
    p.add_argument('--plain-input-len',type=int,default=1024)
    return p


def jobs(a):
    for case in reg.CASES:
        if case.key not in a.case:continue
        folder=a.out/case.key
        cmd=reg.command(a,case,folder/'shadow' if case.draft else folder/'coverage')
        yield case.key,'shadow' if case.draft else 'coverage',cmd,None
        if case.draft:continue
        if case.tp==2:
            cmd=reg.command(a,case,folder/'shadow')
            cmd[cmd.index('--coverage-audit')]='--tp2-serving-shadow'
            yield case.key,'shadow',cmd,None
        else:
            # Offline same-state driver explicitly exercises the ordinary
            # dynamic sampler; actual HTTP coverage is measured separately.
            cmd=[sys.executable,str(a.checkout/'scripts/verify_same_state.py'),
                 '--model',case.model,'--dtype','half','--tp','1',
                 '--batch-sizes','16','32','--max-m','32','--fixed-m',
                 '--input-len',str(a.plain_input_len),'--output-len',str(a.output_len),
                 '--waves',str(a.plain_waves),'--max-model-len','8192',
                 '--gpu-memory-utilization','.9','--kv-cache-memory-bytes','8589934592',
                 '--temperature','.6','--sample-k','20','--top-p','.95','--seed','1270000',
                 '--seed-mode','auto','--progressive-base-bits','5','--assume-rn',
                 '--verify-dynamic-sampling','--out',str(folder/'shadow')]
            yield case.key,'shadow',cmd,a.devices.split(',')[0]


def natural_spec(a,key):
    p=a.timed_root/key
    man=read(p/'manifest.json')
    case=next(c for c in reg.CASES if c.key==key)
    if not man.get('complete') or man.get('diagnostic'):
        raise ValueError('not a completed timed source')
    settings=man['settings']
    if settings.get('platform','L40S')!=matrix.case_platform(a,case):
        raise ValueError('timed source platform differs')
    expected=dict(model=case.model,tp=case.tp,dtype=case.dtype,draft_model=case.draft,
                  base_bits=case.bits,temperature=.6,top_k=20,top_p=.95,
                  spec_sparse_union=a.spec_sparse_union)
    if case.tp==2:
        expected.update(tp2_spec_device_fallback=True,tp2_spec_global_cutoff=True,
                        tp2_spec_draft=True,tp2_spec_draft_mode='native')
    if any(settings.get(k)!=v for k,v in expected.items()):
        raise ValueError('timed source flags differ')
    if man.get('dataset_sha256')!=sha(a.input_dataset):
        raise ValueError('timed source dataset differs')
    cov=read(a.timed_root/'route_coverage.json')
    records=[dict(r,source_revision=man.get('git_revision'),source='prior_timed_run')
             for r in cov if r['case']==key]
    if not records:raise ValueError('no natural coverage records')
    return records


def summarize(a,status):
    results=[]; coverage=[]
    for key in a.case:
        folder=a.out/key
        spec=next(c for c in reg.CASES if c.key==key).draft is not None
        p=folder/'shadow'
        item=next((s for s in status if s['case']==key and s['kind']=='shadow'),{})
        verdict='PENDING' if not item else 'INCOMPLETE'
        checked=bad=draft=None
        if (p/'accuracy.json').is_file():
            obj=read(p/'accuracy.json')
            rs=obj.get('rows',[])
            checked=sum(int(r['checked_tokens']) for r in rs)
            bad=sum(int(r['mismatched_tokens']) for r in rs)
            if rs:
                verdict='PASS' if obj.get('passed') and item.get('returncode')==0 else 'FAIL'
            coverage.append(dict(case=key,role='target',scope='same_state_offline',
                observed_rows=sum(int(r['attempted_tokens']) for r in rs),
                compact_rows=sum(int(r['compact_fast_tokens']) for r in rs)))
        elif (p/'shadow_accuracy.json').is_file():
            obj=read(p/'shadow_accuracy.json')
            checked=obj.get('checked_rows'); bad=obj.get('mismatched_rows',obj.get('mismatched_steps'))
            draft=obj.get('draft_checked_rows')
            verdict='PASS' if obj.get('passed') and item.get('returncode')==0 else 'FAIL'
        results.append(dict(case=key,status=verdict,checked_target=checked,
                            mismatch=bad,checked_draft=draft,
                            scope='spec_live_shadow' if spec else 'ordinary_dynamic_shadow' if 'tp1' in key else 'ordinary_live_shadow'))
        if spec:
            try:
                coverage.extend(natural_spec(a,key))
            except (OSError,ValueError,KeyError) as e:
                coverage.append(dict(case=key,role='target_sampling',scope='natural_source_unavailable',issue=str(e)))
        elif (folder/'coverage/route_coverage.json').is_file():
            coverage.extend(dict(case=key,**r) for r in read(folder/'coverage/route_coverage.json'))
    write(a.out/'final_audit.json',dict(results=results,coverage=coverage,jobs=status))
    def fmt(v):return '—' if v is None else str(v)
    lines=['# Same-state Native audit','',
           '| Case | Result | Target rows/tokens | Mismatch (rows or Spec steps) | Draft rows |',
           '|---|---|---:|---:|---:|']
    for r in results:
        lines.append('| '+' | '.join(fmt(r[k]) for k in ('case','status','checked_target','mismatch','checked_draft'))+' |')
    lines+=['','## Coverage (different scopes; never combine denominators)','',
            '| Case | Role | Scope | Rows | Compact | Rescue | Stock | Compact % | Fast % (if counted) | Direct rows | Device replay % |',
            '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in coverage:
        n=r.get('observed_rows'); c=r.get('compact_rows')
        rate=100*c/n if n and c is not None and 0<=c<=n else None
        pct=lambda x: None if x is None else f'{x:.2f}%'
        lines.append('| '+' | '.join(map(fmt,[r['case'],r['role'],r['scope'],n,c,r.get('rescue_rows'),
            r.get('stock_rows'),pct(rate),
            pct(100*r['fast_rows']/n if n and r.get('fast_rows') is not None and 0<=r['fast_rows']<=n else None),
            r.get('direct_rows'),pct(r.get('device_pct'))]))+' |')
    lines+=['','Spec natural coverage comes from the previous timed run, not forced shadow.',
            'TP1 Plain same-state uses the offline dynamic sampler; HTTP serving coverage is separate.',
            'Missing evidence is not zero. PASS is empirical same-state agreement, not a universal proof.']
    (a.out/'final_audit.md').write_text('\n'.join(lines)+'\n')
    return results


def main(argv=None):
    a=parser().parse_args(argv)
    matrix.validate(argparse.Namespace(**vars(a),retries=0))
    if a.compare or a.reuse_stock_root or a.plain_waves<1 or a.plain_input_len<1:
        raise ValueError('untimed audit only; positive waves and input length required')
    for k in ('out','checkout','input_dataset','timed_root'):
        setattr(a,k,getattr(a,k).resolve())
    if a.dry_run:
        for key,kind,cmd,gpu in jobs(a):
            print(f'{key} {kind}: '+(f'CUDA_VISIBLE_DEVICES={gpu} ' if gpu else '')+shlex.join(cmd))
        return 0
    if not a.input_dataset.is_file():raise ValueError('missing dataset')
    a.out.mkdir(parents=True,exist_ok=False)
    status=[]
    for key,kind,cmd,gpu in jobs(a):
        env=dict(os.environ)
        env['PYTHONPATH']=str(a.checkout)+os.pathsep+env.get('PYTHONPATH','')
        if gpu is not None:
            # Do not inherit unrelated experimental flags from shell.
            env={k:v for k,v in env.items() if not k.startswith('LIGHTHEAD_') and k!='USE_LIGHTHEAD'}
            env['CUDA_VISIBLE_DEVICES']=gpu
        print(f'[final audit] {key} {kind}',flush=True)
        try:
            rc=subprocess.run(cmd,env=env,cwd=a.checkout).returncode
        except OSError as e:
            print(str(e),flush=True);rc=127
        status.append(dict(case=key,kind=kind,returncode=rc))
        summarize(a,status)
    return int(any(s['returncode'] for s in status) or any(r['status']!='PASS' for r in summarize(a,status)))
