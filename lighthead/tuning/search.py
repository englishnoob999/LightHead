"""Shape-based conservative native tuning. No model-dependent table."""
import itertools,json,copy,math

def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)

def admissible(c,n,k):
    # Explicit candidates use FP32 accumulation, a single CTA K traversal,
    # and no inter-warp K split. Layer representation and MMA backend are unchanged.
    if not isinstance(c,dict) or c.get('use_stream_k') is not False or c.get('use_f16_accum',False):return False
    try:b,w=c['block_shape'],c['warp_shape'];bm,bn,bk=b;wm,wn,wk=w
    except (KeyError,TypeError,ValueError):return False
    if any(type(v) is not int or v<=0 for v in (*b,*w)):return False
    if bn<64 or bn&(bn-1) or n%bn or k%bk or bk!=wk:return False
    if any(v%u or (v//u)&(v//u-1) for v,u in zip(b,w)):return False
    threads=math.prod(v//u for v,u in zip(b,w))*32
    if not 128<=threads<=256:return False
    return c.get('num_stages',2)>=2 and c.get('num_ctas_per_sm',1) in (1,2,3,4)

def candidates(base,m,n,k,max_candidates):
    """Round-robin geometry and pipeline families; bounded deterministic search."""
    if not isinstance(base,dict) or 'block_shape' not in base or 'warp_shape' not in base:raise ValueError('unsupported heuristic config')
    b=list(base['block_shape']);w=list(base['warp_shape']);seen=set();out=[]
    def add(block,warp,**kw):
        c=copy.deepcopy(base);c.update(block_shape=list(block),warp_shape=list(warp),use_stream_k=False);c.update(kw)
        # Heuristic num_sms may encode a shape-specific one-wave cap. Do not
        # change it speculatively; the native config validator remains authoritative.
        if not admissible(c,n,k):return
        key=canonical(c)
        if key not in seen:seen.add(key);out.append(c)
    stages=int(base.get('num_stages') or 3);ctas=int(base.get('num_ctas_per_sm') or 1)
    add(b,w)
    for st,ct in [(2,ctas),(3,ctas),(4,ctas),(5,ctas),(stages,1),(stages,2),(3,1),(3,2)]:add(b,w,num_stages=st,num_ctas_per_sm=ct)
    # Keep backend, layout, and K reduction fixed. Explore small M tiles and N parallelism.
    if base.get('mma_type','mma')=='mma':
        for bm,bn in itertools.product(dict.fromkeys([max(16,2**math.ceil(math.log2(m))),b[0],max(16,b[0]//2)]),dict.fromkeys([128,256,64,b[1]])):
            for bk in dict.fromkeys([b[2],64,128]):
                for wn in [bn//4,bn//2]:
                    if wn<16:continue
                    wm=bm if wn==bn//4 else bm//2
                    if wm<8:continue
                    add((bm,bn,bk),(wm,wn,bk),num_stages=stages,num_ctas_per_sm=ctas)
    # Vary cache policy only on a geometry already accepted by the static rules.
    for c in list(out[:8]):
        q=dict(c,evict_weights_first=not c.get('evict_weights_first',False));add(q.pop('block_shape'),q.pop('warp_shape'),**q)
    return out[:max_candidates]

def split_indices(rows,m,train_batches,holdout_batches):
    # The two sets never share capture row indices. Fixed chronological split.
    cut=(rows//2)//m*m
    nt=min(train_batches,cut//m);nh=min(holdout_batches,(rows-cut)//m)
    if min(nt,nh)<1:raise ValueError(f'not enough disjoint capture rows for M={m}')
    return [list(range(i*m,(i+1)*m)) for i in range(nt)],[list(range(cut+i*m,cut+(i+1)*m)) for i in range(nh)]
