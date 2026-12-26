"""Normalize existing asynchronous graph/host evidence without adding GPU work.

A missing counter is None, not zero. Never divide counters from different
snapshot epochs or call device replay a certified/sparse fast path.
"""
import re


def _record(scope,role,*,rows=None,compact=None,rescue=None,native_packet=None,stock=None,
            direct=None,bypass=None,device_rows=None,device_total=None,**details):
    return dict(scope=scope,role=role,observed_rows=rows,compact_rows=compact,
        rescue_rows=rescue,native_packet_rows=native_packet,stock_rows=stock,direct_rows=direct,
        bypass_rows=bypass,device_rows=device_rows,device_total_rows=device_total,
        compact_pct=(100*compact/rows if rows and compact is not None and 0<=compact<=rows else None),
        device_pct=(100*device_rows/device_total if device_total and device_rows is not None and
                    0<=device_rows<=device_total else None),**details)


def _latest_by_shape(pattern,log):
    # Snapshots are cumulative, not deltas. Retain only the last per shape.
    answer={}
    for m in re.finditer(pattern,log):
        answer[int(m[1])]=m.groups()[1:]
    return answer


def ordinary_tp1(diag):
    if not diag or not isinstance(diag.get('counts'),dict):return _record('no_row_snapshot','target')
    counts=diag['counts'];ms={int(m[1]) for k in counts
        if (m:=re.fullmatch(r'lighthead_runtime_m(\d+)_route[0-5]',k))}
    if not ms:return _record('no_row_snapshot','target')
    route=[sum(m*int(counts.get(f'lighthead_runtime_m{m}_route{i}',0)) for m in ms) for i in range(6)]
    direct=sum(int(counts.get(f'lighthead_runtime_m{m}_exact_direct_token_rows',0)) for m in ms)
    direct_observed=any(f'lighthead_runtime_m{m}_exact_direct_token_rows' in counts for m in ms)
    native=sum(int(counts.get(f'lighthead_runtime_m{m}_exact_native_union_rows',0)) for m in ms)
    native_observed=any(f'lighthead_runtime_m{m}_exact_native_union_rows' in counts for m in ms)
    # route5 is a mixed candidate/dense row rescue; do not call every row a
    # successful sparse row. These are batch-route row equivalents.
    return _record('sampled_batch_route_rows','target',rows=sum(route),
        compact=route[0]+route[1],stock=sum(route[2:5]),rescue=route[5],
        direct=direct if direct_observed else None,
        bypass=sum(int(m[1])*int(v) for k,v in counts.items()
                   if (m:=re.fullmatch(r'lighthead_runtime_bypass_m(\d+)',k))),
        native_union_rows=native if native_observed else None,
        partial_batch_rows=route[5],route_rows=route)


def spec_tp1(log,role):
    rows=_latest_by_shape(rf'TP1 speculative {role} M=(\d+): graph steps [^\n]*?host rows replay=(\d+) bypass=(\d+); graph rows ([^\n]*)',log)
    if not rows:
        if role=='draft':
            mapped=re.findall(r'TP1 speculative draft mapped stats steps=(\d+) rows=(\d+) bypass=(\d+)',log)
            if mapped:
                steps,replayed,bypassed=map(int,mapped[-1])
                return _record('mapped_draft_host_rows',role,host_replay_rows=replayed,bypass=bypassed,sampled_steps=steps)
        return _record('no_row_snapshot',role)
    per=[];host_replay=host_bypass=0
    for m,(replayed,bypassed,description) in sorted(rows.items()):
        host_replay=max(host_replay,int(replayed));host_bypass=max(host_bypass,int(bypassed))
        data={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',description)}
        data['capture_m']=m;per.append(data)
    if role=='target_sampling':
        keys=('certified','dense_rescue','full_fallback')
        if not all(all(k in p for k in keys) for p in per):return _record('incomplete_graph_snapshots',role,by_capture=per)
        compact,rescue,stock=(sum(p[k] for p in per) for k in keys)
        direct=sum(p['direct'] for p in per) if all('direct' in p for p in per) else None
        return _record('sampled_graph_rows_by_capture',role,rows=compact+rescue+stock,
            compact=compact,rescue=rescue,stock=stock,direct=direct,bypass=host_bypass,
            host_replay_rows=host_replay,by_capture=per)
    # Draft's padded graph includes physical rows. Preserve the graph metrics,
    # not a ratio against its unrelated real-row host denominator.
    return _record('sampled_draft_graph_rows_by_capture',role,host_replay_rows=host_replay,
                   bypass=host_bypass,by_capture=per)


def tp2_device(log,spec=False):
    stem='TP2 spec device' if spec else 'TP2 device'
    matches=re.findall(stem+r' fallback replay M=\d+ Q=\d+; no CPU decision readback steps=(\d+)/(\d+) rows=(\d+)/(\d+)',log)
    dev,total=(map(int,matches[-1][2:]) if matches else (None,None))
    stats=re.findall(r'TP2 spec device stats steps=(\d+) rows=(\d+) compact=(\d+) sampler_rescue=(\d+) native_packet=(\d+) full_head=(\d+)',log) if spec else []
    if stats:
        steps,rows,compact,rescue,native,stock=map(int,stats[-1])
        return _record('sampled_device_graph_rows','target_sampling',rows=rows,compact=compact,
            rescue=rescue,native_packet=native,stock=stock,device_rows=dev,device_total=total,
            accounting_ok=rows==compact+rescue+native+stock,sampled_steps=steps)
    if not spec:
        audit=re.findall(r'TP2 ordinary device coverage steps=(\d+) rows=(\d+) primary=(\d+) sparse_rescue=(\d+) dense_rescue=(\d+) sampler_rescue=(\d+) stock=(\d+) dropped=(\d+)',log)
        if audit:
            steps,rows,primary,rescue,dense,retry,stock,dropped=map(int,audit[-1])
            return _record('sampled_natural_device_rows','target',rows=rows,compact=primary,
                rescue=rescue,stock=stock,device_rows=dev,device_total=total,dense_rescue_rows=dense,
                sampler_rescue_rows=retry,fast_rows=primary+rescue,accounting_ok=rows==primary+rescue+dense+stock,
                sampled_steps=steps,dropped_snapshots=dropped,sampling_every_steps=16)
    if not spec and not matches:
        shape=_latest_by_shape(r'TP2 serving routes M=(\d+) seen_steps=(\d+) bypass_steps=(\d+) [^\n]*?attempted_rows=(\d+) fast_rows=(\d+) primary_rows=(\d+) sparse_rescue_rows=(\d+) dense_fallback_rows=(\d+) full_stock_rows=(\d+) compact_sampler_rescue_rows=(\d+)',log)
        if shape:
            v=[list(map(int,r)) for r in shape.values()]
            return _record('sampled_host_route_rows','target',rows=sum(r[2] for r in v),
                compact=sum(r[4] for r in v),rescue=sum(r[5] for r in v),stock=sum(r[7] for r in v),
                dense_rescue_rows=sum(r[6] for r in v),
                bypass=sum(m*int(r[1]) for m,r in shape.items()),fast_rows=sum(r[3] for r in v),
                sampler_rescue_rows=sum(r[8] for r in v))
    if spec and not matches:
        old=re.findall(r'TP2 spec routes M=\d+ steps=\d+ attempted=(\d+) compact=(\d+) sampler_rescue=(\d+) native_packet=(\d+) stock=(\d+)',log)
        if old:
            rows,compact,rescue,native,stock=map(int,old[-1])
            return _record('sampled_host_route_rows','target_sampling',rows=rows,compact=compact,
                rescue=rescue,native_packet=native,stock=stock,accounting_ok=rows==compact+rescue+native+stock)
    return _record('device_replay_coverage_only' if matches else 'no_row_snapshot',
                   'target_sampling' if spec else 'target',device_rows=dev,device_total=total)


def report(log,tp,spec,diag=None):
    if tp==1:
        return [spec_tp1(log,'target_sampling'),spec_tp1(log,'draft')] if spec else [ordinary_tp1(diag)]
    outcome=[tp2_device(log,spec)]
    if spec:
        all_rows=re.findall(r'TP2 (?:BF16 MTP coverage M=\d+ route=\w+|spec all coverage) device_steps=(\d+)/(\d+) device_rows=(\d+)/(\d+)',log)
        if all_rows:
            ds,ts,dr,tr=map(int,all_rows[-1])
            outcome.append(_record('all_verification_host_rows','target_sampling',rows=tr,
                device_rows=dr,device_total=tr,device_steps=ds,total_steps=ts))
        # Both-rank observed shapes, not a measured per-row ratio.
        shapes={}
        for m,mode,rank in re.findall(r'TP2 speculative draft replay M=(\d+) Q=\d+ mode=(certified|native_compact) rank=(\d+)',log):
            shapes.setdefault(mode,{}).setdefault(int(rank),set()).add(int(m))
        by_mode={mode:sorted(set.intersection(*r.values())) if len(r)==2 else [] for mode,r in shapes.items()}
        outcome.append(_record('draft_replay_shapes_only','draft',replay_shapes=by_mode))
    return outcome


def warnings_for_run(coverage,spec_evidence,*,draft_requested=False,device_requested=False):
    warnings=[]
    if spec_evidence:
        if not spec_evidence.get('target_replay'):
            warnings.append('target acceleration not observed')
        if draft_requested and not spec_evidence.get('draft_replay'):
            warnings.append('EAGLE3 draft acceleration not observed; Native draft')
    if device_requested:
        # Prefer the full verification denominator over graph-local snapshots.
        full=[r for r in coverage if r.get('scope')=='all_verification_host_rows']
        measured=full or [r for r in coverage if r.get('device_pct') is not None]
        if not measured:
            warnings.append('device replay coverage not available')
        else:
            pct=measured[-1].get('device_pct')
            if pct is not None and pct<99.:
                warnings.append(f'device replay {pct:.2f}% of {measured[-1]["scope"]}; inspect fallback coverage')
    return warnings
