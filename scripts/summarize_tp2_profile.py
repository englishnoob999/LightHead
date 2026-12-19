#!/usr/bin/env python3
"""Extract rank-local TP2 profiling timings and candidate counts into CSV."""
import argparse
import csv
import json
import sys
from pathlib import Path

TIMES=('local_head_gpu','coarse_gpu','seed_preparation_gpu','seed_total_gpu','threshold_gpu',
       'initial_screen_gpu','refinement_gpu','validate_gpu','query_sparse_rescue_gpu',
       'query_dense_fallback_gpu','nccl_gpu','sampler_gpu','graph_gpu','stock_runner_gpu')
COUNTS=tuple('candidate_'+stage+'_'+kind+'_count' for stage in
             ('initial','refine1','refine2','refine3') for kind in ('mean','max'))


def rows(root):
    for path in sorted(root.rglob('diagnostics.json')):
        ranks=json.loads(path.read_text())
        if not isinstance(ranks,list):continue
        for i,d in enumerate(ranks):
            for key,metrics in d.get('meta',{}).get('profile',{}).items():
                m,route=key.split('/',1)
                row=dict(path=str(path.relative_to(root)),rank=i,m=int(m.split('=')[1]),route=route,
                         samples=max((v.get('count',0) for v in metrics.values()),default=0))
                for name in TIMES:row[name+'_us']=metrics.get(name,{}).get('mean_us')
                for name in COUNTS:row[name]=metrics.get(name,{}).get('mean_count')
                yield row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('--out',type=Path)
    a=p.parse_args()
    data=list(rows(a.root))
    if not data:p.error('no TP2 profile records found')
    def write(f):
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    if a.out:
        with a.out.open('w',newline='') as f:write(f)
    else:write(sys.stdout)


if __name__=='__main__':main()
