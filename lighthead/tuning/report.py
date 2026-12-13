"""CPU-only result summary; show even partial/failed searches."""
import argparse,csv,json
from pathlib import Path
from collections import Counter

def summarize(root):
    z=json.loads((root/'manifest.json').read_text());print('complete=',z['complete'],'source=',z.get('source'))
    if not z['complete']:print('incomplete; no live tuning plan authorized')
    p=root/'candidates.csv'
    if not p.exists():return
    with p.open() as f:rs=list(csv.DictReader(f))
    shapes=z.get('shapes',{})
    if not shapes and (root/'partial.json').exists():shapes=json.loads((root/'partial.json').read_text())
    for m in sorted({r['m'] for r in rs},key=int):
        rr=[r for r in rs if r['m']==m];passed=[r for r in rr if r['status']=='passed' and r['graph_us']];print(f'M={m}: candidates={dict(Counter(r["status"] for r in rr))}')
        rejected=[r for r in rr if r['status']=='rejected'];print('  reject reasons:',dict(Counter((r.get('phase',''),r.get('exception_type',''),r.get('error','')) for r in rejected)))
        if passed:
            base=next((r for r in passed if r['index']=='0'),None);best=min(passed,key=lambda r:float(r['graph_us']));print(f'  GEMM fastest index={best["index"]} us={float(best["graph_us"]):.2f} approx_bad={best.get("approx_bad")} initial_bad={best.get("initial_bound_bad")} ratio_max={best.get("stock_interval_ratio_max")}')
            if base:print(f'  GEMM best/base speedup={float(base["graph_us"])/float(best["graph_us"]):.3f}x')
        if m not in shapes:continue
        s=shapes[m];print(f'  winner={s["index"]} config={s["config"]}')
        a,b=s['baseline_gemm_us'],s['tuned_gemm_us'];x,y=s['holdout_baseline_us'],s['holdout_tuned_us'];print(f'  GEMM train {a:.2f} -> {b:.2f} us ({a/b:.3f}x); Head+Sampler holdout {x:.2f} -> {y:.2f} us ({x/y:.3f}x) train={s["train_batches"]} holdout={s["holdout_batches"]} bad={s["holdout_bad"]} initial_bad={s["initial_holdout_bad"]}')
    print('Head timings include fallbacks; not E2E. Approximate bit differences are diagnostic, not rejection. RN assumptions remain conditional.')

def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();summarize(a.root)
if __name__=='__main__':main()
