"""Validate the transferred opaque algorithm evidence independently of CUDA."""
def signature_fallback(q,allow=False):
    policy=q.get('signature_policy','strict')
    if policy not in ('strict','bitwise_fallback') or (policy=='bitwise_fallback' and not allow):
        raise RuntimeError('invalid or disabled Native kernel signature policy')
    return policy=='bitwise_fallback'


def validate_native_record(q,m,*,allow_signature_fallback=False):
    relaxed=signature_fallback(q,allow_signature_fallback)
    if q.get('backend')!='lt_transfer' or q.get('m')!=m:raise RuntimeError('native rescore wrong backend/M')
    full=q['full_algo'];blob=full['descriptor']
    if not isinstance(blob,str) or not blob or len(blob)%2:raise RuntimeError('invalid algo descriptor')
    try:bytes.fromhex(blob)
    except ValueError as e:raise RuntimeError('invalid algo descriptor') from e
    if ((not relaxed and full['kernels']!=q['stock_kernels']) or (relaxed and (not isinstance(full['kernels'],list) or not full['kernels'] or not isinstance(q['stock_kernels'],list) or not q['stock_kernels'])) or full['eager_bits_bad']!=0 or full['graph_bits_bad']!=0 or full['tested_values']<=0 or type(full['workspace']) is not int or full['workspace']<0):raise RuntimeError('full algorithm not qualified')
    seen=set()
    for r in q['records']:
        c=r['capacity']
        if type(c) is not int or c<1 or c in seen or r['m']!=m or r['compute_m']!=m:raise RuntimeError('invalid capacity record')
        seen.add(c)
        if r['qualified'] and (r.get('descriptor')!=blob or r.get('conditional_bits_bad')!=0 or type(r.get('workspace')) is not int or r['workspace']<0):raise RuntimeError('invalid transferred algorithm')
        if relaxed and r['qualified'] and (r['eager_bits_bad']!=0 or r['graph_bits_bad']!=0 or r['tested_values']<=0
                or not isinstance(r['kernels'],list) or not r['kernels']
                or r['kernel_match'] is not (r['kernels']==q['stock_kernels'])):
            raise RuntimeError('invalid bitwise signature fallback evidence')
    return q
