"""Summarize independent development measurement jobs; absent metrics remain absent."""
import argparse,csv,json
from pathlib import Path
from lighthead.utils.common import csvwrite


def report(root):
    root=Path(root);mf=json.loads((root/'manifest.json').read_text());rows=[]
    for job in mf.get('results',[]):
        f=Path(job['path'])/'comparison.csv'
        if not f.is_file():continue
        with f.open() as h:
            for r in csv.DictReader(h):
                if job.get('tp')==2:
                    mode=r['mode'];z=dict(target='e2e',tp=2,tp_strategy=r.get('strategy','distributed_refinement'),method='stock' if mode=='stock' else 'lighthead',m=job['m'],mode='validation' if mode=='audit' else mode,harness=r['harness'],staggered=r.get('staggered',''))
                    if mf['metric'] in ('speed','all') and mode in ('stock','speed'):z.update(tok_s=r['tok_s'],speedup_vs_stock=r['speedup'])
                    if mf['metric'] in ('accuracy','all') and mode=='audit':z.update(validation_errors=r['audit_bad'],validated_rank_steps=r['validated_rank_steps'],matching_token_positions=r['matching_token_positions'],total_tokens=r['total_tokens'],compact_certified=r['compact_certified'],global_fallback=r['global_fallback'])
                    if mode!='stock':
                        for field in ('exact_sequences','total_sequences','matching_token_positions','total_tokens','rank0_attempted','global_fast','global_fallback','compact_certified','candidate_native'):
                            if field in r:z[field]=r[field]
                        attempts=int(r.get('rank0_attempted') or 0)
                        if attempts:z['fast_fraction_observed']=int(r.get('global_fast') or 0)/attempts
                    if mode!='stock' and r.get('gather_bytes_per_step') is not None:z['gather_bytes_per_step']=r['gather_bytes_per_step']
                    if mode!='stock':
                        for field in ('normal_head_collectives','normal_host_decisions','rank0_wire_collectives','rank1_wire_collectives','rank0_host_decisions','rank1_host_decisions','normal_head_graph_replays','rank0_head_graph_replays','rank1_head_graph_replays','remote_gather_bytes','broadcast_bytes','rank0_representative_samples','rank1_representative_samples','observed_m'):
                            if field in r:z[field]=r[field]
                    if mode=='audit' and r.get('local_wire_rejected_after_rescore_rows') is not None:z['local_wire_rejected_after_rescore_rows']=r['local_wire_rejected_after_rescore_rows']
                    rows.append(z)
                elif job['target']=='e2e' and job['method']!='qrita':
                    mode=r['mode'];z=dict(target='e2e',tp=1,harness=r.get('harness','http'),staggered=r.get('staggered',''),method='stock' if mode=='stock' else 'lighthead',m=job['m'],mode='validation' if mode=='audit' else mode)
                    if mf['metric'] in ('speed','all') and mode in ('stock','speed'):z.update(tok_s=r['output_tok_s'],p95_tpot_ms=r['p95_tpot_ms'],speedup_vs_stock=r['speedup_vs_stock'])
                    if mf['metric'] in ('accuracy','all') and mode=='audit':z.update(validation_errors=r['audit_bad'],validated_tokens=r['attempted_tokens'],fast_fraction=r['fast_fraction_observed'],matching_token_positions=r['matching_token_positions'],total_tokens=r['total_tokens'])
                    if mode!='stock':
                        for field in ('exact_sequences','total_sequences','matching_token_positions','total_tokens','attempted_tokens','fast_fraction_observed','route_counts_async'):
                            if field in r:z[field]=r[field]
                    rows.append(z)
                else:rows.append(dict(target=job['target'],**r))
    # Same-task speed ratios only; separate process measurements, not paired ratios.
    dense={(r.get('m'),r.get('suite')):float(r['mean_us']) for r in rows if r.get('target')=='head' and r.get('method')=='stock' and r.get('mean_us')}
    for r in rows:
        key=(r.get('m'),r.get('suite'))
        if r.get('target')=='head' and key in dense and r.get('mean_us'):r['speedup_vs_stock_mean_ratio']=dense[key]/float(r['mean_us'])
    csvwrite(root/'summary.csv',rows)
    for r in rows:print(r)
    print('Complete:',mf.get('complete'),'failed jobs:',len(mf.get('failures',[])),'not applicable:',len(mf.get('skipped',[])),'summary:',root/'summary.csv')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();root=a.root
    if (root/'manifest.json').is_file():report(root)
    else:
        for path in sorted((root/'evaluations').glob('*/manifest.json')):report(path.parent)
if __name__=='__main__':main()
