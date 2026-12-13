"""CPU-only, fail-visible summary of model generalization results."""
import argparse,csv,json,statistics
from pathlib import Path
from collections import Counter
from lighthead.utils.common import quantile

def readcsv(p):
    with p.open() as f:return list(csv.DictReader(f))

def report(root,ms):
    print('\n===',root,'===')
    for name in ('capture','tune','dispatch','raw_int5','tp2'):
        p=root/name/'manifest.json'
        if p.exists():
            z=json.loads(p.read_text());print(name,'complete=',z.get('complete'), 'rows=',z.get('rows',z.get('input_rows')), 'M coverage=',z.get('counts_by_m',z.get('batches_by_m','')))
    f=root/'dispatch'/'dispatch_plan.json';steps=root/'dispatch'/'steps.csv'
    if f.exists() and steps.exists():
        plan=json.loads(f.read_text());rr=readcsv(steps)
        print('M holdout_batches selected us mean_union p95_union p99_union max_union route_counts audit_bad')
        for m in ms:
            q=plan['shapes'].get(str(m))
            if not q:continue
            xs=[r for r in rr if r['phase']=='holdout' and int(r['m'])==m and int(r['index'])==q['index']]
            if not xs:continue
            u=[int(r['union']) for r in xs];print(m,len(xs),q['choice'],round(statistics.mean(float(r['plain_us']) for r in xs),2),round(statistics.mean(u),2),quantile(u,.95),quantile(u,.99),max(u),dict(Counter(r['route'] for r in xs)),sum(int(r['audit_bad']) for r in xs))
    f=root/'raw_int5'/'rows.csv'
    if f.exists():
        rr=readcsv(f);print('RAW INT5 M rows top1_match topk_recall MAE max_abs')
        for m in ms:
            r=[x for x in rr if int(x['m'])==m]
            if r:print(m,len(r),statistics.mean(x['top1_equal']=='True' for x in r),statistics.mean(float(x['topk_recall']) for x in r),statistics.mean(float(x['mean_abs']) for x in r),max(float(x['max_abs']) for x in r))
    print('C stock_tok/s speed_tok/s ratio audit_bad audit_attempted_tokens audit_fast_frac audit_eligible_coverage P95_TPOT(ms)')
    for m in ms:
        p=root/f'live_c{m}';f=p/'comparison.csv'
        if not f.exists():continue
        manifest=json.loads((p/'manifest.json').read_text());r={x['mode']:x for x in readcsv(f)};s=r.get('speed');a=r.get('audit');b=r.get('stock')
        if not manifest.get('complete') or not (s and a and b):print(m,'INCOMPLETE',list(r));continue
        print(m,b['output_tok_s'],s['output_tok_s'],s['speedup_vs_stock'],a['audit_bad'],a['attempted_tokens'],a['fast_fraction_observed'],float(a['attempted_tokens'])/max(1,float(a['total_tokens'])),s['p95_tpot_ms'])
    f=root/'tp2'/'steps.csv'
    if f.exists():
        rr=readcsv(f);print('TP2 diagnostic only (rank-local timings, no NCCL; global sampler audit)')
        print('M batches tokens bad rank0_head_fallback rank1_head_fallback rank0_us rank1_us')
        for m in ms:
            r=[x for x in rr if int(x['m'])==m]
            if r:print(m,len(r),m*len(r),sum(int(x[k]) for x in r for k in ('missing','retained_bad','filter_bad','token_bad')),sum(x['r0_head_sparse']!='True' for x in r),sum(x['r1_head_sparse']!='True' for x in r),statistics.mean(float(x['r0_local_path_us']) for x in r),statistics.mean(float(x['r1_local_path_us']) for x in r))

def main():
    p=argparse.ArgumentParser();p.add_argument('roots',nargs='+',type=Path);p.add_argument('--batch-sizes',nargs='+',type=int,default=[1,2,4,8,16]);a=p.parse_args()
    for root in a.roots:report(root,a.batch_sizes)
if __name__=='__main__':main()
