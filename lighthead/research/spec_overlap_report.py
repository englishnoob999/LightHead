"""Summarize final cumulative per-bucket timing and candidate overlap records."""
import re


def report(log):
    timing={};overlap={}
    for line in log.splitlines():
        m=re.search(r'\[LightHead\] spec timing (target|draft) Q=(\d+) (.*)',line)
        if not m:
            m=re.search(r'\[LightHead\] spec candidate overlap Q=(\d+) stage=(initial|terminal) (.*)',line)
            if not m:continue
            q,stage,tail=m.groups()
            row=dict(q=int(q),stage=stage)
            for key,value in re.findall(r'(\w+)=([^\s]+)',tail):
                row[key]=None if value=='NA' else float(value) if '.' in value else int(value)
            key=(row['q'],stage)
            if key not in overlap or row['samples']>=overlap[key]['samples']:overlap[key]=row
        else:
            role,q,tail=m.groups()
            row=dict(q=int(q),role=role)
            for key,value in re.findall(r'(\w+)=([^\s]+)',tail):row[key]=float(value)
            key=(role,row['q'])
            if key not in timing or row['samples']>=timing[key]['samples']:timing[key]=row
    data=dict(timing=[timing[k] for k in sorted(timing)],overlap=[overlap[k] for k in sorted(overlap)])
    fields=('q','samples','mean_M','mismatches','coarse_us','seed_us','initial_bounds_us',
            'refine_us','validate_us','graph_us','stock_us','initial_candidates_per_row','terminal_candidates_per_row')
    labels=('Q','Samples','Mean M','Mismatches','Coarse µs','Seed µs','Initial µs','Refine µs',
            'Validate µs','Graph µs','Stock µs','Initial/row','Terminal/row')
    def table(rows, labels, fields):
        lines=['| '+' | '.join(labels)+' |','|'+'|'.join(['---:']*len(labels))+'|']
        for row in rows:
            def val(k):
                v=row.get(k)
                return '—' if v is None else f'{v:.2f}' if isinstance(v,float) else str(v)
            lines.append('| '+' | '.join(val(k) for k in fields)+' |')
        return lines
    md=['# TP1 speculative target diagnostic','',
        'Untimed paired GPU spans. Q is the graph bucket, M the actual verification rows. Do not use HTTP throughput from this run.','']
    md+=table([r for r in data['timing'] if r['role']=='target'],labels,fields)
    md+=['','## Projection and sampling graph (µs)','']
    md+=table([r for r in data['timing'] if r['role']=='target'],
        ('Q','LH total','LH project','LH post','Stock head','Stock rejection','Direct','Native union','Sampler rescue','Dense rescue'),
        ('q','lh_us','lh_project_us','lh_post_us','stock_head_us','stock_reject_us','direct_us','native_union_us','sampler_rescue_us','dense_rescue_us'))
    targets=[r for r in data['timing'] if r['role']=='target']
    if any('seed_select_us' in r for r in targets):
        md+=['','## Seed stage breakdown (µs)','']
        md+=table(targets,('Q','Norm','Select','Setup','Gather/projection','Bounds','Finalize','Tiled active','Tile-max active','Per tile'),
            ('q','seed_norm_us','seed_select_us','seed_setup_us','seed_project_us','seed_bounds_us','seed_finalize_us','tiled_seed_active','tile_max_seed_active','tile_max_per_tile'))
    bounds=[dict(q=r['q'],per_tile=r.get('tile_max_per_tile',0),
                 cutoff=r['seed_bound_sum']/r['seed_bound_valid_rows'],
                 finite_pct=100*r['seed_bound_valid_rows']/r['mean_M'])
            for r in targets if r.get('seed_bound_valid_rows',0)>0]
    if bounds:
        md+=['','## Actual certified seed cutoff (sampled replay)','']
        md+=table(bounds,('Q','Per tile (0=native)','Mean cutoff','Finite rows %'),
                  ('q','per_tile','cutoff','finite_pct'))
        md+=['','Different runs may see different hidden states; use same-state raw proxy below to isolate seed selection quality.']
    quality=[]
    for row in targets:
        for r in (1,2,4):
            prefix=f'seed_r{r}_'
            count=row.get(prefix+'valid_rows',0)
            if count>0:
                quality.append(dict(q=row['q'],per_tile=r,valid_rows=round(count*row['samples']),
                    overlap=100*row[prefix+'overlap_sum']/count,
                    raw_kth_gap=row[prefix+'gap_sum']/count,
                    worse=100*row[prefix+'worse_rows']/count))
    data['seed_quality']=quality
    if quality:
        md+=['','## Same-state seed quality (Native full-head raw logit proxy)','']
        md+=table(quality,('Q','Per tile','Valid rows','Seed overlap %','Native kth gap','Worse rows %'),
            ('q','per_tile','valid_rows','overlap','raw_kth_gap','worse'))
        md+=['','Positive gap = weaker kth raw logit among hints than full coarse top-S seed IDs. This is not the certified lower endpoint or a timing measurement.']
    if any('native_initial_union_ids' in r for r in targets):
        md+=['','## Native union pruning (mean per sampled replay)','']
        md+=table(targets,('Q','Pruning active','Pruned rows','Removed row candidates','Initial union distinct IDs'),
            ('q','pruned_union_active','native_pruned_rows','native_removed_candidates','native_initial_union_ids'))
    uncertainty=[]
    for row in targets:
        if 'unc_rows' not in row:continue
        complete=row.get('unc_complete_rows',0)
        full=row.get('unc_full_union_ids',0)
        item={key:val for key,val in row.items() if key.startswith('unc_')}
        item.update(q=row['q'],samples=row['samples'],
            ambiguous_per_row=row['unc_ambiguous_candidates']/complete if complete else None,
            reduction_pct=100*(1-row['unc_ambiguous_union_ids']/full) if full else None)
        uncertainty.append(item)
    data['uncertain_candidates']=uncertainty
    if uncertainty:
        md+=['','## Exact direct: candidate-level Native rescue opportunity (mean per replay)','']
        md+=table(uncertainty,('Q','Samples','Rows','Pending','Native union rows','Complete eligible','Ineligible','No ambiguous','Full candidates','Possible top-k','Ambiguous','Ambiguous/eligible row','Mean row max','Full union IDs','Ambiguous union IDs','Ideal reduction %'),
            ('q','samples','unc_rows','unc_pending_rows','unc_union_rows','unc_complete_rows','unc_ineligible_union_rows','unc_no_ambiguous_rows','unc_total_candidates','unc_potential_candidates','unc_ambiguous_candidates','ambiguous_per_row','unc_max_per_row','unc_full_union_ids','unc_ambiguous_union_ids','reduction_pct'))
        md+=['','Only complete interval packets among rows about to enter the Native head union are compared. Ineligible rows still require the legacy route. Lower kth threshold and strict upper-bound filtering retain ties; zero and non-singleton FP16 intervals count as ambiguous. Distinct IDs measure ideal weight-row reduction, not actual GEMM work or latency. Missing data means exact-direct diagnostic was not active. Timing includes diagnostic bookkeeping.']
    if any('dense_failed_rows' in r for r in targets):
        buckets=sorted({int(k[7:-4]) for r in targets for k in r if re.fullmatch(r'dense_q\d+_pct',k)})
        md+=['','## Dense rescue work per sampled replay','']
        md+=table(targets,('Q','Failed rows','Computed rows','Full step %','Partial step %')+
            tuple(f'Q{q} step %' for q in buckets),
            ('q','dense_failed_rows','dense_computed_rows','dense_full_pct','dense_partial_pct')+
            tuple(f'dense_q{q}_pct' for q in buckets))
        md+=['','Computed rows include padding: original M-bucket on full rescue, selected Q on partial rescue.']
    md+=['','## Same-request candidate overlap (non-seed IDs only)','']
    md+=table(data['overlap'],('Q','Stage','Samples','Groups','Rows','Occurrences','Distinct within requests','Ideal reuse %','Adjacent Jaccard %','Excluded groups','Position','Screen invalid','Count/cap','IDs'),
        ('q','stage','samples','groups','rows','occurrences','unique','ideal_reuse_pct','adjacent_jaccard_pct','excluded_groups','excluded_position','excluded_bad','excluded_count','excluded_ids'))
    md+=['','Ideal reuse = 1 − sum of per-request union sizes / total candidate occurrences. This bounds weight-row reads under perfect reuse, not latency. Adjacent Jaccard is intersection/union summed over adjacent positions.',
        'Only same-state matched sampled replays, complete multi-row requests, valid distinct IDs, and rows with ≤16,384 candidates are included. Excluded groups are reported. Missing initial data is not zero overlap. Seed IDs are not counted.','']
    return data,'\n'.join(md)
