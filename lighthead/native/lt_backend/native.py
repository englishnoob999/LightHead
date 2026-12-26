"""Explicit cuBLASLt transfer, strict empirical qualification and fresh recheck.
The full opaque descriptor is restored using the same cuBLASLt version, not reconstructed from an ID.
No CUDA profiler or heuristic search in replay. No global F.linear patch.
"""
from .native_record import validate_native_record
from .lt import Library,build,loaded_libraries

def open_library(folder):
    folder.mkdir(parents=True,exist_ok=True)
    before=loaded_libraries();lib=Library(build(folder))
    if before!=loaded_libraries():raise RuntimeError('cuBLAS libraries changed during wrapper load')
    return lib

class Native:
    def __init__(self,lib,w,m,budget,algos,*,scratch=None):
        import torch
        self.m=m;self.n,self.d=w.shape;self.lib=lib;self.budget=budget;self.dtype=w.dtype
        self.full=lib.plan(m,self.n,self.d,budget,algos,self.dtype)
        self.scratch=scratch
        self.workspace=scratch.lt if scratch is not None else torch.empty(max(1,budget),dtype=torch.uint8,device=w.device)
        if self.workspace.numel()<max(1,budget) or self.workspace.device!=w.device:raise ValueError('shared Lt workspace mismatch')
        self.index=None;self.plans={}
    def linear(self,x,w):
        import torch
        cap=w.shape[0]
        if cap not in self.plans:raise RuntimeError(f'unqualified Lt capacity M={self.m} cap={cap}')
        dst,needed=self.plans[cap];y=torch.empty((self.m,cap),dtype=x.dtype,device=x.device)
        dst.run(self.full,self.index,w,x,y,self.workspace,needed);return y
    def prepare_full_linear(self):
        # AlgoCheck is a startup operation, never called inside capture.
        status,needed=self.full.check(self.full,self.index)
        if status:raise RuntimeError(f'unqualified full Lt M={self.m}: {status}')
        self._full_checked=(self.index,needed)

    def full_linear(self,x,w):
        """Use the already qualified full descriptor and caller-owned workspace."""
        import torch
        cached=getattr(self,'_full_checked',None)
        if cached is None or cached[0]!=self.index:raise RuntimeError('full Lt descriptor not prepared')
        y=torch.empty((self.m,self.n),dtype=x.dtype,device=x.device)
        self.full.run(self.full,self.index,w,x,y,self.workspace,cached[1])
        return y

    def add(self,cap):
        p=self.lib.plan(self.m,cap,self.d,self.budget,0,self.dtype);status,needed=p.check(self.full,self.index)
        if status:p.close();return status,needed
        self.plans[cap]=(p,needed);return 0,needed
    def drop(self,cap):
        p,_=self.plans.pop(cap);p.close()
    def close(self):
        for c in list(self.plans):self.drop(c)
        self.full.close()


def capture(fn,device):
    import torch
    side=torch.cuda.Stream(device=device);side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(2):fn()
    torch.cuda.current_stream(device).wait_stream(side);torch.cuda.synchronize(device)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):y=fn()
    return g,y


def capture_conditional(fn,device,shape,dtype):
    import torch
    from lighthead.integration.graph_runtime.conditional import capture_if
    flag=torch.ones((),device=device,dtype=torch.bool)
    y=torch.empty(shape,device=device,dtype=dtype)
    side=torch.cuda.Stream(device=device);side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):y.copy_(fn())
    torch.cuda.current_stream(device).wait_stream(side);torch.cuda.synchronize(device)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y.fill_(123.)
        capture_if(g,flag,lambda:y.copy_(fn()))
    flag.zero_();g.replay()
    if not bool((y==123.).all().item()):raise RuntimeError('conditional Lt false branch executed')
    flag.fill_(True)
    return g,y,flag


def qualify_explicit_full(backend,w,xs):
    """Fresh exact full-width eager + conditional replay check on this weight.

    No torch F.linear is captured in the conditional graph. The native
    Torch projection is evaluated outside capture as the reference.
    """
    import torch
    import torch.nn.functional as F
    from lighthead.native.qualification_tools.dispatch import bits_bad
    if not xs or tuple(w.shape)!=(backend.n,backend.d) or w.dtype!=backend.dtype or not w.is_contiguous():
        return False
    if any(tuple(x.shape)!=(backend.m,backend.d) or x.dtype!=w.dtype or x.device!=w.device or not x.is_contiguous() for x in xs):
        return False
    backend.prepare_full_linear()
    refs=tuple(F.linear(x,w) for x in xs)
    if any(not bool(torch.isfinite(ref).all()) or bits_bad(backend.full_linear(x,w),ref) for x,ref in zip(xs,refs)):
        return False
    xx=xs[0].clone()
    g,y,_flag=capture_conditional(lambda:backend.full_linear(xx,w),w.device,(backend.m,backend.n),w.dtype)
    for x,ref in zip(xs,refs):
        xx.copy_(x);g.replay()
        if bits_bad(y,ref):return False
    return True


def probes(w,m,caps,count,stock_fn,seed):
    import torch
    import torch.nn.functional as F
    from lighthead.native.qualification_tools.dispatch import bits_bad
    if count<1 or not caps or max(caps)>w.shape[0]:raise ValueError('invalid probes/caps')
    rng=torch.Generator(device='cpu').manual_seed(seed+m)
    ids=torch.randperm(w.shape[0],generator=rng)[:max(caps)].to(w.device)
    xs=[];refs=[]
    for j in range(count):
        x=torch.randn((m,w.shape[1]),generator=rng)*(.125,1.,4.,.5)[j%4]
        if j%4==3:x[:,::2]*=8
        x=x.to(device=w.device,dtype=w.dtype);ref=stock_fn(x)
        if not bool(torch.isfinite(ref).all()) or bits_bad(ref,F.linear(x,w)):raise RuntimeError('stock projection mismatch/nonfinite')
        xs.append(x);refs.append(ref)
    return rng,ids,xs,refs


def test_full(b,w,xs,refs,stock_sig=None,*,require_kernel_match=True):
    import torch
    from lighthead.native.qualification_tools.dispatch import bits_bad,signature
    status,needed=b.full.check(b.full,b.index)
    if status:return None
    xx=xs[0].clone();y=torch.empty((b.m,b.n),device=w.device,dtype=w.dtype)
    def fn():b.full.run(b.full,b.index,w,xx,y,b.workspace,needed);return y
    eb=0
    for x,ref in zip(xs,refs):xx.copy_(x);eb+=bits_bad(fn(),ref)
    if eb:return None
    sig=signature(fn,w.device) if stock_sig is not None else None
    if stock_sig is not None and (not sig or (require_kernel_match and sig!=stock_sig)):return None
    g,gy=capture(fn,w.device);gb=0
    for x,ref in zip(xs,refs):xx.copy_(x);g.replay();gb+=bits_bad(gy,ref)
    if gb:return None
    return dict(descriptor=b.full.descriptor(b.index),attrs=b.full.attrs(b.index),workspace=needed,kernels=sig,eager_bits_bad=eb,graph_bits_bad=gb,tested_values=len(xs)*b.m*b.n)


def test_cap(b,w,cap,rng,ids,xs,refs,seed_count,stock_sig=None,*,require_kernel_match=True):
    import torch
    from lighthead.native.qualification_tools.dispatch import bits_bad,signature
    status,needed=b.add(cap)
    rec=dict(m=b.m,compute_m=b.m,capacity=cap,descriptor=b.full.descriptor(b.index),workspace=needed,qualified=False,kernel_match=False,kernels=[],eager_bits_bad=0,graph_bits_bad=0,conditional_bits_bad=0,tested_values=0,status=status)
    if status:return rec
    packed=w.index_select(0,ids[:cap]) if b.scratch is None else b.scratch.gather(cap,w.shape[1])
    if b.scratch is not None:packed.copy_(w.index_select(0,ids[:cap]))
    xx=xs[0].clone()
    def fn():return b.linear(xx,packed)
    sig=signature(fn,w.device) if stock_sig is not None else None
    g,gy=capture(fn,w.device);cg,cy,flag=capture_conditional(fn,w.device,(b.m,cap),w.dtype);eb=gb=cb=values=0
    patterns=[(torch.arange(a,device=w.device),pad) for a in sorted({1,min(cap,b.m*seed_count),max(1,cap//2),cap}) for pad in ('zero','row0') if a<cap or pad=='row0']
    patterns.append((torch.randint(cap,(min(cap,b.m*seed_count),),generator=rng).to(w.device),'row0'))
    for idx,pad in patterns:
        active=idx.numel();sel=ids[idx];packed.zero_();packed[:active].copy_(w.index_select(0,sel))
        if pad=='row0' and active<cap:packed[active:].copy_(w[:1].expand(cap-active,-1))
        for x,ref in zip(xs,refs):
            xx.copy_(x);target=ref.index_select(1,sel);e=fn();eb+=bits_bad(e[:,:active].contiguous(),target)
            g.replay();gb+=bits_bad(gy[:,:active].contiguous(),target)
            cg.replay();cb+=bits_bad(cy[:,:active].contiguous(),target);values+=b.m*active
    match=stock_sig is None or sig==stock_sig
    rec.update(kernels=sig or [],kernel_match=match,eager_bits_bad=eb,graph_bits_bad=gb,conditional_bits_bad=cb,tested_values=values,qualified=(match or (not require_kernel_match and bool(sig))) and eb==0 and gb==0 and cb==0 and values>0)
    del g,gy,cg,cy,flag
    if not rec['qualified']:b.drop(cap)
    return rec


def discover_descriptor(b,w,caps,rng,ids,xs,refs,seed_count,sig,*,strict):
    """Strict first-choice discovery; fallback searches for a usable capacity too.

    Even in fallback mode record the real kernel signature and compare every
    full, gathered, graph and conditional replay against the same Stock bits.
    """
    for i in range(len(b.full)):
        b.index=i
        full=test_full(b,w,xs,refs,sig,require_kernel_match=strict)
        if full is None:continue
        records=[]
        for c in sorted(set(caps)):
            r=test_cap(b,w,c,rng,ids,xs,refs,seed_count,sig,require_kernel_match=strict);records.append(r)
            print(f'[native qualification] M={b.m} cap={c} qualified={r["qualified"]} kernel_match={r["kernel_match"]} eager_bad={r["eager_bits_bad"]} graph_bad={r["graph_bits_bad"]} conditional_bad={r["conditional_bits_bad"]}',flush=True)
        # Preserve the former strict path's choice (first full match). Only
        # the opt-in fallback continues looking when its final cap fails.
        if strict or any(r['capacity']==max(caps) and r['qualified'] for r in records):
            return full,records
        for c in list(b.plans):b.drop(c)
    return None,[]


def select_qualified_descriptor(b,w,caps,rng,ids,xs,refs,seed_count,sig,*,allow_signature_fallback=False):
    full,records=discover_descriptor(b,w,caps,rng,ids,xs,refs,seed_count,sig,strict=True)
    fallback=False
    if allow_signature_fallback and (full is None or not any(r['capacity']==max(caps) and r['qualified'] for r in records)):
        for c in list(b.plans):b.drop(c)
        print(f'[LightHead] M={b.m} strict Native unavailable; trying bitwise-only signature fallback',flush=True)
        full,records=discover_descriptor(b,w,caps,rng,ids,xs,refs,seed_count,sig,strict=False)
        fallback=full is not None
    if full is None:raise RuntimeError(f'no full strict Lt descriptor for M={b.m}'+(' (bitwise signature fallback also unavailable)' if allow_signature_fallback else ''))
    return full,records,fallback


def qualify(lib,w,m,caps,seed_count,count,stock_fn,budget,algos,*,allow_signature_fallback=False):
    from lighthead.native.qualification_tools.dispatch import signature,bits_bad
    import torch
    b=Native(lib,w,m,budget,algos)
    try:
        rng,ids,xs,refs=probes(w,m,caps,count,stock_fn,12900)
        import torch.nn.functional as F
        sig=signature(lambda:F.linear(xs[0],w),w.device)
        from . import bf16_stock_precision as bsp
        stock_precision=bsp.requested(torch,w.dtype)
        evidence=None
        if stock_precision:
            if allow_signature_fallback:raise RuntimeError('BF16 stock precision: bitwise-only signature fallback is prohibited')
            evidence=bsp.probe(torch,stock_fn,xs,refs,sig=sig)
            print(f'[LightHead] BF16 stock precision M={m} stock flag probe={evidence}',flush=True)
            if evidence['strict_bits_bad'] or not evidence['signature_equal']:
                raise RuntimeError('BF16 stock precision: Stock projection changes when reduced precision is disabled')
        xx=xs[0].clone();g,y=capture(lambda:stock_fn(xx),w.device)
        for x,ref in zip(xs,refs):
            xx.copy_(x);g.replay()
            if bits_bad(y,ref):raise RuntimeError('stock eager/graph mismatch')
        del g,y
        full,records,fallback=select_qualified_descriptor(b,w,caps,rng,ids,xs,refs,seed_count,sig,allow_signature_fallback=allow_signature_fallback)
        native=[r['capacity'] for r in records if r['qualified']]
        q=dict(backend='lt_transfer',m=m,lt_version=int(lib.lib.hs_version()),stock_kernels=sig,full_algo=full,records=records,native=native,m1=native if m==1 else [],note='Strict empirical qualification, not mathematical all-input equivalence.')
        if fallback:
            q.update(signature_policy='bitwise_fallback',note='Empirical bitwise signature fallback; different kernel names allowed, not mathematical all-input equivalence.')
            print(f'[LightHead] M={m} Native bitwise signature fallback qualified caps={native}',flush=True)
        if stock_precision:
            q['bf16_stock_precision']=evidence
            print(f'[LightHead] BF16 stock precision M={m} descriptor={full["attrs"]}',flush=True)
            bsp.validate(q)
        validate_native_record(q,m,allow_signature_fallback=allow_signature_fallback)
        return b,q
    except BaseException:
        b.close()
        raise


def restore(lib,w,m,caps,q,seed_count,count,stock_fn,budget,algos,*,verify_stock=False,scratch=None,allow_signature_fallback=False,optional_caps=()):
    # NVIDIA supports serializing the complete opaque descriptor with the same
    # cuBLAS version. The trusted cache also binds software, GPU and weights.
    # No heuristic search or profiler in cached startup. Recheck all required
    # shapes and preserve strict fail-closed behavior on any mismatch.
    validate_native_record(q,m,allow_signature_fallback=allow_signature_fallback)
    version=q.get('lt_version')
    if type(version) is not int or version!=int(lib.lib.hs_version()):
        raise RuntimeError('cached Lt library version missing/changed; refresh audit')
    b=Native(lib,w,m,budget,0,**({'scratch':scratch} if scratch is not None else {}))
    try:
        b.index=b.full.import_descriptor(q['full_algo']['descriptor'],version)
        if b.full.attrs(b.index)!=q['full_algo']['attrs']:
            raise RuntimeError('cached Lt descriptor attributes changed; refresh audit')
        rng,ids,xs,refs=probes(w,m,caps,count,stock_fn,129100)
        import torch
        from . import bf16_stock_precision as bsp
        stock_precision=bsp.requested(torch,w.dtype)
        if stock_precision:bsp.validate(q)
        if verify_stock:
            from lighthead.native.qualification_tools.dispatch import bits_bad
            xx=xs[0].clone();g,y=capture(lambda:stock_fn(xx),w.device)
            for x,ref in zip(xs,refs):
                xx.copy_(x);g.replay()
                if bits_bad(y,ref):raise RuntimeError('stock eager/graph mismatch')
            del g,y
        full=test_full(b,w,xs,refs)
        if full is None or full['workspace']!=q['full_algo']['workspace']:raise RuntimeError('cached full Lt recheck failed')
        old={r['capacity']:r for r in q['records']};results=[]
        for c in caps:
            r=test_cap(b,w,c,rng,ids,xs,refs,seed_count)
            if not r['qualified'] or r['workspace']!=old[c]['workspace']:
                if c in optional_caps:
                    if c in b.plans:b.drop(c)
                    print(f'[LightHead] M={m} optional Native rescue cap={c} failed fresh bit checks; retaining base capacities',flush=True)
                    continue
                raise RuntimeError(f'cached Lt recheck failed cap={c}')
            results.append({k:r[k] for k in ('capacity','eager_bits_bad','graph_bits_bad','conditional_bits_bad','tested_values','workspace')})
        if stock_precision:print(f'[LightHead] BF16 stock precision M={m} fresh bit checks passed; attrs={q["full_algo"]["attrs"]}',flush=True)
        print(f'[native restore] M={m} serialized Lt descriptor restored; fresh bit checks passed',flush=True)
        return b,results
    except BaseException:
        b.close()
        raise
