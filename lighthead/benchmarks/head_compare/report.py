"""Print latency/quality for train-selected configurations, no cross-task ranking."""
import argparse,csv,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path);p.add_argument('--all',action='store_true',help='show all per-family train-selected holdout rows');a=p.parse_args()
    meta=json.loads((a.out/'manifest.json').read_text());print('complete:',meta.get('complete'),'all_requested_success:',meta.get('all_requested_success'),'errors:',len(meta.get('errors',[])))
    with (a.out/'comparison.csv').open() as f:rows=list(csv.DictReader(f))
    selected=json.loads((a.out/'selected.json').read_text());best={}
    # Select overall fastest CSV config and FlashHead config by TRAIN latency only.
    for r in selected:
        key=(str(r['m']),r['suite'],r['method'],('official' if r['config'].get('backend')=='official' else 'port') if r['method']=='flashhead' else '');v=best.get(key)
        if v is None or r['mean_us']<v['mean_us']:best[key]=r
    for suite in ('head','greedy','filtered','categorical'):
        rr=[r for r in rows if r['suite']==suite]
        if not rr:continue
        print('\n===',suite,'===');print('M method label mean_us paired_speedup_vs_reference top1_id_match topk_recall candidate_missing head_bit_bad / head_values fallback status')
        for r in sorted(rr,key=lambda r:(int(r['m']),r['method'],r['label'])):
            k=(r['m'],suite,r['method'],('official' if r['label'].endswith('_official') else 'port') if r['method']=='flashhead' else '')
            if not a.all and r['method']!='flashsampling_ada_port' and k in best and r['label']!=best[k]['label']:continue
            def f(key):
                v=r.get(key,'');return f'{float(v):.4f}' if v else '-'
            print(r['m'],r['method'],r['label'],f('mean_us'),f('paired_speedup'),f('top1_match'),f('topk_recall'),r.get('cert_missing') or '-',r.get('head_bit_bad') or '-', '/',r.get('head_values') or '-',f('fallback_fraction'),r['status'])
    if meta.get('errors'):print('\nSome configurations failed. See errors.json; missing numbers are NOT successful measurements.')
if __name__=='__main__':main()
