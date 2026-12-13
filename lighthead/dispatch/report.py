import argparse,csv,json,statistics
from collections import Counter
from pathlib import Path

def summarize(root):
    root=Path(root);meta=json.loads((root/'manifest.json').read_text());print('complete=',meta['complete'],'source=',meta.get('source'))
    if not (root/'steps.csv').is_file():return
    with (root/'steps.csv').open() as f:rows=list(csv.DictReader(f))
    for m in sorted({int(r['m']) for r in rows}):
        print(f'=== M={m} ===')
        for phase in ('train','holdout'):
            for idx in sorted({int(r['index']) for r in rows if int(r['m'])==m and r['phase']==phase}):
                rr=[r for r in rows if int(r['m'])==m and r['phase']==phase and int(r['index'])==idx];ts=[float(r['plain_us']) for r in rr if r['plain_us']];routes=Counter(r['route'] for r in rr)
                if ts:print(f'  {phase:7s} #{idx} {rr[0]["mode"]:14s} caps={rr[0]["caps"]} IF={rr[0]["conditional_nodes"]} mean={statistics.mean(ts):.2f}us p50={statistics.median(ts):.2f}us routes={dict(routes)} bad={sum(int(r["audit_bad"]) for r in rr)}')
        p=meta.get('shapes',{}).get(str(m))
        if p:print(f'  winner={p["index"]} proposed={p["proposed"]} choice={p["choice"]} holdout={p["holdout_baseline_us"]:.2f}->{p["holdout_selected_us"]:.2f}us ({p["holdout_baseline_us"]/p["holdout_selected_us"]:.3f}x)')
    print('Standalone paired graph timings including natural fallbacks; not E2E.')

def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();summarize(a.root)
if __name__=='__main__':main()
