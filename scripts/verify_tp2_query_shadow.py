#!/usr/bin/env python3
"""Untimed TP2 query-mode comparison against native sampling of identical hidden rows.

Reuse an existing complete benchmark arm's workload. The model follows the
query path trajectory; a native projection and seeded sampling are run on
the very same selected hidden rows. No independent Stock trajectory or
throughput result is used for the verdict.
"""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--from-run',type=Path,required=True,help='Complete benchmark arm, not matrix root')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--batch-sizes',type=int,nargs='+')
    p.add_argument('--waves',type=int,default=1)
    p.add_argument('--output-len',type=int)
    p.add_argument('--warmup-output-len',type=int)
    p.add_argument('--seed-mode',choices=['native','rowwise','rowwise_splitk'],help='Override source arm seed projection')
    p.add_argument('--query-mode',choices=['direct_fused','direct_fused_global'],help='Override source arm mode')
    p.add_argument('--assume-rn',action='store_true',required=True)
    a=p.parse_args()
    if any(x is not None and x<1 for x in (a.waves,a.output_len,a.warmup_output_len)):
        p.error('positive workload lengths required')
    from lighthead.research.same_state import source_workloads
    from lighthead.research.e2e_accuracy import shorten_workloads, run_worker
    from lighthead.utils.common import csvwrite,write
    workloads=list(shorten_workloads(source_workloads(a.from_run,a.batch_sizes),a.waves,a.output_len,a.warmup_output_len))
    if not workloads or any(s['tp']!=2 or s.get('split_int8_high_bits') is not None for s,_ in workloads):
        p.error('source must use TP2 progressive INT5')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    rows=[];jobs=[]
    def save(complete=False):
        write(out/'manifest.json',dict(complete=complete,diagnostic_only=True,same_state_native=True,same_state_topk_audit=True,jobs=jobs))
        if rows:csvwrite(out/'shadow_accuracy.csv',rows)
    save()
    for settings,bank in workloads:
        c=settings['concurrency'];root=out/f'c{c}';root.mkdir()
        folder=root/'speed1';folder.mkdir()
        work=root/'workload.json';write(work,bank)
        settings=dict(settings,workload=str(work),tp_profile=False,tp2_query_fallback=True,
                      tp2_query_mode=a.query_mode or settings.get('tp2_query_mode','legacy'),
                      tp2_seed_mode=a.seed_mode or settings.get('tp2_seed_mode','native'),
                      tp2_query_shadow=True,audit_head=False,compare_qrita=False)
        if settings['tp2_query_mode'] not in ('direct_fused','direct_fused_global'):
            p.error('source uses a retired query mode; specify --query-mode direct_fused or direct_fused_global')
        if settings['tp2_query_mode']=='direct_fused_global' and settings['tp2_seed_mode']!='native':
            p.error('global threshold requires native seed')
        f=folder/'config.json'
        write(f,dict(root=str(folder),settings=settings,mode='speed',verification=True,show_progress=True))
        rc=run_worker(f,folder/'worker.log',show_progress=True)
        jobs.append(dict(c=c,path=str(folder.relative_to(out)),returncode=rc));save()
        if rc:raise RuntimeError(f'query shadow worker failed: {folder}/worker.log')
        z=json.loads((folder/'result.json').read_text())
        if not (z.get('same_state_native') and z.get('same_state_topk_audit') and z.get('diagnostic_only') and z.get('complete') and 'tok_s' not in z):
            raise RuntimeError('invalid or timed shadow result')
        row=dict(c=c,query_mode=settings['tp2_query_mode'],seed_mode=settings['tp2_seed_mode'],total_tokens=z['tokens'],
                 attempted_rows=z['attempted_rows'],full_stock_rows=z['full_stock_rows'],
                 checked_rows=z['shadow_checked_rows'],mismatched_rows=z['shadow_mismatch_rows'],
                 token_match_pct=z['shadow_token_match_pct'],
                 checked_pct_of_total=100*z['shadow_checked_rows']/z['tokens'],
                 native_not_in_packet=z['shadow_native_not_in_packet'],
                 reference_rank_disagreements=z['shadow_ref_rank_bad'],
                 actual_rank_disagreements=z['shadow_actual_rank_bad'])
        row.update(topk_audit_pass=z['shadow_topk_audit_pass'])
        row.update({name.removeprefix('shadow_'):z[name] for name in (
            'shadow_topk_checked_rows','shadow_topk_id_missing','shadow_topk_id_missing_rows',
            'shadow_topk_strict_missing','shadow_topk_strict_missing_rows',
            'shadow_topk_tie_shortfall','shadow_topk_tie_shortfall_rows',
            'shadow_topk_cutoff_ties_missing','shadow_topk_cutoff_ties_missing_rows',
            'shadow_packet_topk_wrong_rows','shadow_packet_invalid_rows',
            'shadow_reference_invalid_rows','shadow_mask_checked_rank_rows',
            'shadow_mask_missing','shadow_mask_missing_rows','shadow_threshold_violation_rows',
            'shadow_retained_logits','shadow_retained_logit_bit_mismatch',
            'shadow_retained_logit_value_mismatch','shadow_logit_max_abs_error')})
        rows.append(row);save()
        print(row,flush=True)
    save(True)
    print('Same-state shadow results:',out/'shadow_accuracy.csv',flush=True)
    return 2 if any(r['mismatched_rows'] or not r['topk_audit_pass'] for r in rows) else 0


if __name__=='__main__':raise SystemExit(main())
