"""Validate the transferred opaque algorithm evidence independently of CUDA."""
def validate_native_record(q,m):
    if q.get('backend')!='lt_transfer' or q.get('m')!=m:raise RuntimeError('native rescore wrong backend/M')
    full=q['full_algo'];blob=full['descriptor']
    if not isinstance(blob,str) or not blob or len(blob)%2:raise RuntimeError('invalid algo descriptor')
    try:bytes.fromhex(blob)
    except ValueError as e:raise RuntimeError('invalid algo descriptor') from e
    if (full['kernels']!=q['stock_kernels'] or full['eager_bits_bad']!=0 or full['graph_bits_bad']!=0 or full['tested_values']<=0 or type(full['workspace']) is not int or full['workspace']<0):raise RuntimeError('full algorithm not qualified')
    seen=set()
    for r in q['records']:
        c=r['capacity']
        if type(c) is not int or c<1 or c in seen or r['m']!=m or r['compute_m']!=m:raise RuntimeError('invalid capacity record')
        seen.add(c)
        if r['qualified'] and (r.get('descriptor')!=blob or r.get('conditional_bits_bad')!=0 or type(r.get('workspace')) is not int or r['workspace']<0):raise RuntimeError('invalid transferred algorithm')
    return q
