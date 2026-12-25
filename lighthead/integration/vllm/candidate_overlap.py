"""Read-only, untimed diagnostic of weight-row reuse across verification rows.

The only population measured is complete multi-row requests in an actually
replayed bucket. The initial list excludes seeds; a terminal list excludes
seeds too. A union estimates an ideal lower bound on distinct weight rows
read, NOT achievable bandwidth or elapsed time. No candidate is discarded.
"""
from collections import defaultdict

# Bound host transfers; skip an entire request if any row exceeds this cap.
HOST_CAP=16384
FIELDS=('groups','rows','occurrences','unique','adjacent_pairs','adjacent_intersection',
        'adjacent_union','all_common','excluded_groups','excluded_position','excluded_bad',
        'excluded_count','excluded_ids')


def summarize(mapping, positions, counts, lists, bad, vocab, cap=HOST_CAP):
    n=len(mapping)
    if any(len(x)!=n for x in (positions,counts,lists,bad)):
        raise ValueError('diagnostic metadata/list length mismatch')
    groups=defaultdict(list)
    for i,req in enumerate(mapping):groups[int(req)].append(i)
    totals=dict.fromkeys(FIELDS,0)
    for rows in groups.values():
        if len(rows)<2:continue
        rows=sorted(rows,key=lambda i:positions[i])
        # A request's accepted-position rows must be distinct and consecutive.
        reason=None
        if any(positions[b]!=positions[a]+1 for a,b in zip(rows,rows[1:])):
            reason='excluded_position'
        elif any(bad[i] for i in rows):
            reason='excluded_bad'
        elif any(not 0<=counts[i]<=min(cap,vocab) or len(lists[i])<counts[i] for i in rows):
            reason='excluded_count'
        sets=[set(lists[i][:counts[i]]) for i in rows] if reason is None else []
        if reason is None and any(len(s)!=counts[i] or any(not 0<=k<vocab for k in s) for i,s in zip(rows,sets)):
            reason='excluded_ids'
        if reason is not None:
            totals['excluded_groups']+=1;totals[reason]+=1;continue
        totals['groups']+=1;totals['rows']+=len(rows)
        totals['occurrences']+=sum(map(len,sets));totals['unique']+=len(set.union(*sets))
        totals['all_common']+=len(set.intersection(*sets))
        for a,b in zip(sets,sets[1:]):
            totals['adjacent_pairs']+=1;totals['adjacent_intersection']+=len(a&b)
            totals['adjacent_union']+=len(a|b)
    return totals


def collect(state,batch,m,vocab):
    """Called AFTER paired timing/events. Borrowed GPU lists are still live.

    Do not clone a full M*V buffer or retain views across a subsequent replay.
    The caller checks that initial_ids belongs to an unoverwritten source list.
    """
    mapping=batch.expanded_idx_mapping[:m].tolist()
    positions=batch.expanded_local_pos[:m].tolist()
    # Later rescue mutates bad to exclude successfully claimed rows. Never
    # interpret that bookkeeping as a screening failure.
    if 'overlap_screen_bad' not in state:return {}
    bad=state['overlap_screen_bad'][:m].tolist()
    result={}
    for kind in ('initial','terminal'):
        ids=state.get(kind+'_ids')
        if ids is None:continue
        counts=state[kind][:m].tolist()
        # Never transfer more than cap per row, including invalid counts.
        width=min(HOST_CAP,vocab,max((c for c in counts if 0<=c<=HOST_CAP),default=0))
        lists=ids[:m,:width].tolist()
        result[kind]=summarize(mapping,positions,counts,lists,bad,vocab)
    return result


def format_line(q, kind, samples, total):
    occurrences=total['occurrences'];union=total['adjacent_union']
    reuse=f'{100*(occurrences-total["unique"])/occurrences:.2f}' if occurrences else 'NA'
    jaccard=f'{100*total["adjacent_intersection"]/union:.2f}' if union else 'NA'
    all_fields=' '.join(f'{key}={total[key]}' for key in FIELDS)
    return (f'[LightHead] spec candidate overlap Q={q} stage={kind} samples={samples} '
            f'ideal_reuse_pct={reuse} adjacent_jaccard_pct={jaccard} {all_fields}')
