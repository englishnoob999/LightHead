"""GPU event reports for TP1. No torch or vLLM dependency."""
import argparse
import csv
import json
import math
from pathlib import Path

from lighthead.integration.vllm.profiling import GPU_METRICS, COUNT_METRICS, ROUTES

METRICS=GPU_METRICS+COUNT_METRICS
def column(name):
    return name+'_us' if name in GPU_METRICS else name


def validate_profile(groups,mode,attempted,fast):
    if not isinstance(groups,list) or not groups:
        raise RuntimeError('missing TP1 GPU profile samples; inspect diagnostics.json')
    seen=set();graph_rows=fast_rows=stock_head_calls=0
    for g in groups:
        m,q,n,route=(g[k] for k in ('m','capture_m','samples','route'))
        key=m,q,route
        if key in seen or m<0 or n<=0 or (q and not 1<=m<=q) or g['actual_rows']!=m*n:
            raise RuntimeError(f'invalid TP1 profile geometry/counts: {key}')
        seen.add(key)
        if q:
            if mode!='speed' or route not in ROUTES.values():
                raise RuntimeError(f'unexpected captured route {route} in {mode}')
            graph_rows+=m*n
            if route=='fast':fast_rows+=m*n
            elif route=='query_dense_rescue':
                d=g['metrics'].get('query_dense_rows_count',{})
                if d.get('count')!=n or not 1<=d.get('minimum',0)<=d.get('maximum',0)<=min(4,m-1):
                    raise RuntimeError('invalid query rescue row counters')
                fast_rows+=m*n-round(d['mean']*n)
        elif not (route.startswith('stock') or route.startswith('bypass_')):
            raise RuntimeError(f'unexpected stock route {route}')
        metrics=g['metrics']
        for name,d in metrics.items():
            if name not in METRICS or not 1<=d['count']<=n or any(
                    not math.isfinite(d[k]) or d[k]<0 for k in ('mean','p50','p95','minimum','maximum')):
                raise RuntimeError(f'invalid TP1 metric {name}: {key}')
        required=['runner_gpu','graph_gpu'] if q else ['runner_gpu','stock_runner_gpu']
        if any(metrics.get(k,{}).get('count')!=n for k in required):
            raise RuntimeError(f'missing runner/graph timings: {key}')
        d=metrics.get('stock_head_calls_count',{})
        stock_head_calls+=d.get('mean',0)*d.get('count',0)
    if (graph_rows,fast_rows)!=(attempted,fast):
        raise RuntimeError(f'profile/route counter disagreement: observed {(graph_rows,fast_rows)} expected {(attempted,fast)}')
    if mode=='stock' and not stock_head_calls:
        raise RuntimeError('stock LM Head hook observed no projection calls; inspect diagnostics.json')


def _row(groups,*,c,mode,path,repeat,route,m=None,q=None,detail=False):
    n=sum(g['samples'] for g in groups)
    actual=sum(g['actual_rows'] for g in groups)
    padding=sum((g['capture_m']-g['m'])*g['samples'] for g in groups if g['capture_m'])
    graph_samples=sum(g['samples'] for g in groups if g['capture_m'])
    physical=sum(g['capture_m']*g['samples'] for g in groups if g['capture_m'])
    row=dict(c=c,mode=mode,repeat=repeat,path=str(path),m=m,capture_m=q,route=route,
             samples=n,actual_rows=actual,padding_rows=padding,graph_samples=graph_samples,
             stock_samples=n-graph_samples,mean_actual_m=actual/n,
             mean_capture_m=physical/graph_samples if graph_samples else None)
    for name in METRICS:
        d=[g['metrics'][name] for g in groups if name in g['metrics']]
        count=sum(x['count'] for x in d)
        row[column(name)]=sum(x['mean']*x['count'] for x in d)/count if count else None
        # Denominators differ for optional spans: e.g. stock_head_gpu exists
        # only for runner invocations that actually computed sample logits.
        row[column(name)+'_samples']=count
    total=row['runner_gpu_us']*n
    row['runner_total_gpu_us']=total
    row['runner_gpu_us_per_actual_row']=total/actual if actual else None
    for name in ('runner_gpu','graph_gpu'):
        row[name+'_p95_us']=groups[0]['metrics'].get(name,{}).get('p95') if detail else None
    return row


def shape_rows(groups,*,c,mode,path,repeat=1):
    return [_row([g],c=c,mode=mode,path=path,repeat=repeat,route=g['route'],
                 m=g['m'],q=g['capture_m'],detail=True) for g in groups]


def summary_rows(groups,*,c,mode,path,repeat=1):
    by_route={}
    for g in groups:by_route.setdefault(g['route'],[]).append(g)
    return [_row(rows,c=c,mode=mode,path=path,repeat=repeat,route=route)
            for route,rows in [('all_observed',groups),*sorted(by_route.items())]]


def collect(root):
    root=Path(root)
    man=json.loads((root/'manifest.json').read_text())
    if not man.get('profile'):raise ValueError('run is not a diagnostic profile')
    details=[];summary=[]
    for job in man['jobs']:
        folder=root/job['path']
        diag=json.loads((folder/'diagnostics.json').read_text())
        result=json.loads((folder/'result.json').read_text())
        groups=diag['loaded']['lighthead_runtime']['profile']
        validate_profile(groups,job['mode'],result['attempted_tokens'],result['compact_fast_tokens'])
        kwargs=dict(c=job['c'],mode=job['mode'],path=job['path'],repeat=job['repeat'])
        details.extend(shape_rows(groups,**kwargs))
        summary.extend(summary_rows(groups,**kwargs))
    if not details:raise ValueError('no completed TP1 profiling jobs')
    return details,summary


def candidate_oracle_rows(detailed):
    from lighthead.integration.vllm.candidate_oracle import ORACLE_METRICS
    fields=('c','m','capture_m','route','samples','actual_rows','packed_union_count',
            'candidate_initial_mean_count','candidate_terminal_mean_count',
            'candidate_retained_mean_count')+ORACLE_METRICS
    return [{k:r[k] for k in fields} for r in detailed
            if r.get('mode')=='speed' and r.get('oracle_capacity_count_samples',0)]


def main():
    import sys
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--by-shape',action='store_true')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    detail,summary=collect(a.run)
    rows=detail if a.by_shape else summary
    def emit(f):
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    if a.out:
        with a.out.open('w',newline='') as f:emit(f)
    else:emit(sys.stdout)
