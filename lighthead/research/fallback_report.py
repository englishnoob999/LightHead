"""CPU-only reporting. Count output rows once, never sum replicated TP ranks.
Existing compact-fast coverage is retained separately from dense LM Head use.
"""
import re
from lighthead.integration.shape_policy import attempted_shapes


def pct(n,d):
    return 100*n/d if d else None


def tp1_row_counts(counts,m):
    prefix=f'lighthead_runtime_m{m}_'
    routes=[int(counts.get(prefix+f'route{i}',0))*m for i in range(6)]
    partial=routes[5];dense=int(counts.get(prefix+'query_dense_rows',0))
    candidate=int(counts.get(prefix+'query_candidate_rows',0))
    # Every partial step rescues at least one and at most four rows, with
    # at least one already-certified row remaining. Fail closed on counters.
    steps=int(counts.get(prefix+'route5',0))
    rescued=dense+candidate
    valid=(m>1 and steps<=rescued<=min(4,m-1)*steps if steps else rescued==0)
    return dict(routes=routes,compact_fast_tokens=routes[0]+partial-dense,
                query_rescue_steps=steps,query_dense_rows=dense,query_candidate_rows=candidate,
                query_saved_rows=partial-dense,query_accounting_valid=valid)


def fallback_report(diagnostics,tp,qualified,total,attempted,fast,query=False):
    shapes=[]
    if tp==1:
        counts=diagnostics['counts']
        ms=set(attempted_shapes(counts,qualified))
        ms.update(int(match[1]) for key in counts if (match:=re.fullmatch(r'lighthead_runtime_bypass_m(\d+)',key)))
        dispatch=diagnostics.get('loaded',{}).get('lighthead_runtime',{}).get('dispatch_m',{})
        for m in sorted(ms):
            prefix=f'lighthead_runtime_m{m}_'
            query_counts=tp1_row_counts(counts,m);routes=query_counts['routes']
            a=int(counts.get(prefix+'attempted',0))*m
            # Routes 0 and 1 both avoid the full head. Route 1 invokes the
            # native sampler on the retained logits, not the dense projection.
            padded_steps=int(counts.get(prefix+'padded_steps',0))
            row=dict(m=m,capture_m=dispatch.get(str(m),m if m in qualified else None),
                     padded_steps=padded_steps,padded_actual_tokens=m*padded_steps,
                     padding_rows=int(counts.get(prefix+'padding_rows',0)),
                     skipped_padding_rows=int(counts.get(prefix+'skipped_padding_rows',0)),
                     mixed_prefill_attempted_steps=int(counts.get(prefix+'mixed_prefill_attempted',0)),
                     mixed_prefill_attempted_rows=m*int(counts.get(prefix+'mixed_prefill_attempted',0)),
                     attempted_tokens=a,compact_fast_tokens=query_counts['compact_fast_tokens'],
                     compact_sampler_rescue_rows=routes[1]+query_counts['query_candidate_rows'],full_stock_rows=sum(routes[2:5]),
                     dense_fallback_rows=query_counts['query_dense_rows'],stock_split_tie_rows=routes[2],
                     query_rescue_steps=query_counts['query_rescue_steps'],query_saved_rows=query_counts['query_saved_rows'],
                     stock_head_reject_rows=routes[3],stock_sampler_reject_rows=routes[4],
                     bypass_steps=counts.get(f'lighthead_runtime_bypass_m{m}',0),
                     bypass_unqualified_steps=counts.get(f'lighthead_runtime_bypass_unqualified_shape_m{m}',0),
                     bypass_request_policy_steps=counts.get(f'lighthead_runtime_bypass_request_policy_m{m}',0),
                     bypass_tensor_contract_steps=counts.get(f'lighthead_runtime_bypass_tensor_contract_m{m}',0),
                     bypass_workspace_steps=counts.get(f'lighthead_runtime_bypass_workspace_stream_m{m}',0))
            row['route_accounting_complete']=sum(routes)==a and query_counts['query_accounting_valid']
            steps=counts.get(prefix+'attempted',0)
            row['mean_packed_union']=counts.get(prefix+'candidate_sum',0)/steps if steps else None
            row['max_packed_union']=counts.get(prefix+'candidate_max',0)
            shapes.append(row)
    else:
        rank=diagnostics[0]
        counts=rank.get('counts',{})
        ms=set(qualified)|{int(m) for m in rank.get('shapes',{})}
        dispatch=rank.get('meta',{}).get('dispatch_m',{})
        ms.update(int(match[1]) for key in counts if (match:=re.fullmatch(r'bypass_m(\d+)',key)))
        for m in sorted(ms):
            q=rank['shapes'].get(str(m),{})
            a=q.get('attempted_rows',0) if query else m*(q.get('global_fast',0)+q.get('global_fallback',0))
            f=q.get('fast_rows',0) if query else m*q.get('global_fast',0)
            dense=q.get('dense_fallback_rows',0) if query else 0
            full=q.get('full_stock_rows',0) if query else m*q.get('global_fallback',0)
            padded_steps=int(counts.get(f'padded_steps_m{m}',0))
            row=dict(m=m,capture_m=dispatch.get(str(m),m if m in qualified else None),
                     padded_steps=padded_steps,padded_actual_tokens=m*padded_steps,
                     padding_rows=int(counts.get(f'padding_rows_m{m}',0)),
                     skipped_padding_rows=int(counts.get(f'skipped_padding_rows_m{m}',0)),attempted_tokens=a,compact_fast_tokens=f,dense_fallback_rows=dense,
                     full_stock_rows=full,compact_sampler_rescue_rows=q.get('compact_sampler_rescue_rows',0) if query else m*q.get('candidate_native',0),
                     primary_rows=q.get('primary_rows') if query else None,
                     sparse_rescue_rows=q.get('sparse_rescue_rows') if query else None,
                     bypass_steps=counts.get(f'bypass_m{m}',0),
                     mixed_prefill_attempted_steps=int(counts.get(f'mixed_prefill_attempted_m{m}',0)),
                     mixed_prefill_attempted_rows=m*int(counts.get(f'mixed_prefill_attempted_m{m}',0)),
                     stock_split_tie_rows=None,stock_head_reject_rows=None,stock_sampler_reject_rows=None,
                     route_accounting_complete=(a==f+dense+full))
            # Local candidate/union counts are deliberately rank-separated.
            for i,r in enumerate(diagnostics):
                local=r['shapes'].get(str(m),{})
                steps=local.get('union_measured_steps',0)
                row[f'rank{i}_mean_packed_union']=local.get('union_sum',0)/steps if steps else None
                for key in ('rank_local_fused_rows','rank_local_tiled_rows','rank_local_terminal_candidates'):
                    row[f'rank{i}_{key}']=local.get(key)
            for key in range(5):
                row[f'timed_sampler_route{key}_steps']=q.get(f'timed_sampler_route{key}',0)
            shapes.append(row)
    for row in shapes:
        a=row['attempted_tokens'];f=row['compact_fast_tokens']
        row['fallback_pct_of_attempted']=pct(a-f,a)
        row['dense_head_pct_of_attempted']=pct(row['full_stock_rows']+row['dense_fallback_rows'],a)
    full=sum(r['full_stock_rows'] for r in shapes)
    dense=sum(r['dense_fallback_rows'] for r in shapes)
    rescue=sum(r['compact_sampler_rescue_rows'] for r in shapes)
    complete=(sum(r['attempted_tokens'] for r in shapes)==attempted and
              sum(r['compact_fast_tokens'] for r in shapes)==fast and
              all(r['route_accounting_complete'] for r in shapes) and
              0<=fast<=attempted<=total)
    summary=dict(fast_coverage_pct=pct(fast,total),fallback_pct_of_attempted=pct(attempted-fast,attempted),
                 attempted_coverage_pct=pct(attempted,total),unattempted_tokens=total-attempted,
                 full_stock_rows=full,dense_fallback_rows=dense,compact_sampler_rescue_rows=rescue,
                 dense_head_pct_of_attempted=pct(full+dense,attempted) if complete else None,
                 fallback_accounting_complete=complete,
                 fallback_execution_status='NO_ATTEMPTS' if not attempted else 'FALLBACK_ONLY' if not fast else 'OBSERVED_COMPACT',
                 stock_split_tie_rows=sum(r['stock_split_tie_rows'] for r in shapes) if tp==1 else None,
                 stock_head_reject_rows=sum(r['stock_head_reject_rows'] for r in shapes) if tp==1 else None,
                 stock_sampler_reject_rows=sum(r['stock_sampler_reject_rows'] for r in shapes) if tp==1 else None)
    if tp==1:
        summary.update(query_rescue_steps=sum(r['query_rescue_steps'] for r in shapes),
                       query_saved_rows=sum(r['query_saved_rows'] for r in shapes))
    if tp==1 or any(r['padded_steps'] for r in shapes):
        summary.update(padded_steps=sum(r['padded_steps'] for r in shapes),
                       padded_actual_tokens=sum(r['padded_actual_tokens'] for r in shapes),
                       padding_rows=sum(r['padding_rows'] for r in shapes),
                       skipped_padding_rows=sum(r['skipped_padding_rows'] for r in shapes))
        summary['padded_pct_of_attempted']=pct(summary['padded_actual_tokens'],attempted)
    summary.update(mixed_prefill_attempted_steps=sum(r['mixed_prefill_attempted_steps'] for r in shapes),
                   mixed_prefill_attempted_rows=sum(r['mixed_prefill_attempted_rows'] for r in shapes))
    return summary,shapes
