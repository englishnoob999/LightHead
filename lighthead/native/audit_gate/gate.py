"""Pure CPU fail-closed checks for evidence produced by batch native qualification qualification."""
def validated_caps(q,m,requested,seed_count,policy):
    if q.get('m')!=m or policy not in ('smallest','all'):
        raise RuntimeError('invalid qualification shape/policy')
    verified=set()
    for r in q['records']:
        if (r['m']==m and r['compute_m']==m and r['qualified'] is True and r['kernel_match'] is True and r['kernels']==q['stock_kernels'] and r['eager_bits_bad']==0 and r['graph_bits_bad']==0 and r['tested_values']>0):
            verified.add(r['capacity'])
    if set(q['native'])!=verified:
        raise RuntimeError('native qualification record inconsistent')
    caps=sorted(verified.intersection(requested))
    caps=[c for c in caps if c>=m*seed_count]
    return caps[:1] if policy=='smallest' else caps

def qualified_ms(ms,minimum):
    return sorted(int(m) for m,z in ms.items() if z['audited']>=minimum and z['audited']==z['attempted']==sum(z['routes']) and z['routes'][0]>0)
