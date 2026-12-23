"""Compact stochastic verification packets with native one-hot dense rescue.

Good queries avoid materializing the vocabulary. Both acceptance and correction
draw are computed independently per logits row. Final accepted-prefix assembly
uses the original vLLM batch metadata after replay.
"""
import torch
from functools import lru_cache
import triton as tr
import triton.language as tl
from lighthead.integration.vllm.compact_verifier import compact_verify
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature


@lru_cache(maxsize=16)
def native_topk_tie_policy(n,device):
    """Discover actual installed native top-k cutoff contract, once per vocab.

    0: PyTorch includes every cutoff tie.
    1: native Triton keeps exactly k, lowest original IDs on a split tie.
    2: unrecognized, retain native fallback for split ties.
    """
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
    if n<8:return 2
    d=torch.device(device)
    z=torch.full((2,n),-20.,device=d,dtype=torch.float32)
    # Different tie counts, dispersed IDs and exact FP32 scores.
    z[0,0]=5.;z[0,2]=4.
    z[0,torch.tensor([1,n//2,n-1],device=d)]=3.
    z[1,n-1]=5.
    z[1,torch.tensor([0,2,n//2,n-2],device=d)]=4.
    k=torch.full((2,),3,device=d,dtype=torch.int32)
    p=torch.ones(2,device=d,dtype=torch.float32)
    all_ties=z>=z.topk(3,dim=1).values[:,-1:]
    expected=torch.zeros_like(all_ties)
    expected[0,0]=True;expected[0,2]=True;expected[0,1]=True
    expected[1,n-1]=True;expected[1,0]=True;expected[1,2]=True
    try:
        actual=torch.isfinite(apply_top_k_top_p(z.clone(),k,p))
        combined=torch.isfinite(apply_top_k_top_p(z.clone(),k,p*.95))
        if torch.equal(actual,expected) and torch.equal(combined,expected):return 1
        if torch.equal(actual,all_ties) and torch.equal(combined,all_ties):return 0
    except (RuntimeError,TypeError,AttributeError):
        return 2
    return 2


def init_compact(path,x):
    m=x.shape[0];dev=x.device
    path.spec_packet_cap=max(64,path.spec_max_k)
    c=path.spec_packet_cap
    path.spec_packet_keys=torch.full((m,c),path.n,device=dev,dtype=torch.int32)
    path.spec_packet_raw=torch.full((m,c),-torch.inf,device=dev,dtype=x.dtype)
    path.spec_packet_scaled=torch.full((m,c),-torch.inf,device=dev,dtype=torch.float32)
    path.spec_k_threshold=torch.empty(m,device=dev,dtype=torch.float32)
    path.spec_k_tie_limit=torch.full((m,),path.n,device=dev,dtype=torch.int32)
    path.spec_native_ties=native_topk_tie_policy(path.n,str(dev))
    path.spec_packet_good=torch.zeros(m,device=dev,dtype=torch.bool)
    path.spec_next_draft=torch.full((m,),-1,device=dev,dtype=torch.int64)
    path.spec_seeds=torch.arange(m,device=dev,dtype=torch.int64)*12701+13
    path.spec_positions=torch.arange(m,device=dev,dtype=torch.int64)+19
    path.spec_accept=torch.zeros(m,device=dev,dtype=torch.bool)
    path.spec_token=torch.full((m,),-1,device=dev,dtype=torch.int64)
    path.spec_certain=torch.zeros(m,device=dev,dtype=torch.bool)
    path.spec_direct_count=torch.zeros(1,device=dev,dtype=torch.int64)
    path.spec_sampler_rescue_count=torch.zeros_like(path.spec_direct_count)
    # A complete raw top-k packet is useful even when the top-p or
    # acceptance certificate fails. Keep it across the union subgraphs.
    path.spec_candidate_rescue=bool(getattr(path,'spec_candidate_rescue',True))
    path.spec_packet_available=torch.zeros(m,device=dev,dtype=torch.bool)
    path.spec_packet_filtered=torch.zeros_like(path.spec_packet_available)
    path.spec_force_sampler=torch.zeros_like(path.spec_packet_available)
    path.spec_sampler_rescue_enabled=torch.full((),path.spec_candidate_rescue,device=dev,dtype=torch.bool)
    # Upstream Triton top-k/top-p grows process-global scratch across M.
    # Every captured graph must own the exact tensors it borrowed.
    path.spec_filter_buffers={}
    if path.spec_direct:
        # Keep the common direct packet small. Large lists use Native rescue.
        limit=512 if path.spec_direct_mode=="exact" else max(128,path.spec_max_k)
        c=min(limit,max(path.active_caps))
        path.spec_direct_cap=c
        path.spec_direct_keys=torch.empty((m,c),device=dev,dtype=torch.int32)
        path.spec_direct_raw=torch.empty((m,c),device=dev,dtype=x.dtype)
        if c not in path.spec_scaled:
            path.spec_scaled[c]=torch.empty((m,c),device=dev,dtype=torch.float32)


@tr.jit(do_not_specialize=['real'])
def _stage_extra(Mapping,Draft,Positions,Local,Seeds,OD,OP,OS,
                 real,M:tl.constexpr,B:tl.constexpr):
    r=tl.arange(0,B)
    active=r<real
    source=tl.where(active,r,0)
    req=tl.load(Mapping+source,r<M,0)
    pos=tl.load(Positions+source,r<M,0)
    has_next=active&(r+1<real)&(tl.load(Local+r+1,active&(r+1<real),0)!=0)
    next_id=tl.load(Draft+r+1,has_next,-1)
    tl.store(OD+r,next_id,r<M)
    tl.store(OP+r,pos,r<M)
    tl.store(OS+r,tl.load(Seeds+req,r<M,0),r<M)


def stage_extra(path,rows,mapping,draft,pos,local,seeds):
    _stage_extra[(1,)](mapping,draft,pos,local,seeds,path.spec_next_draft,
        path.spec_positions,path.spec_seeds,rows,path.m,tr.next_power_of_2(path.m),num_warps=4)


@tr.jit
def _pack(Keys,Raw,Scaled,KThreshold,PThreshold,TieLimit,Good,PK,PR,PS,Ready,
          N:tl.constexpr,C:tl.constexpr,B:tl.constexpr,Q:tl.constexpr,QB:tl.constexpr,
          Reason=None,Force=None,Available=None,Filtered=None,Enabled=None,ForceSampler=None):
    r=tl.program_id(0)
    good=tl.load(Good+r)
    usable=good
    force_sampler=False
    if Reason is not None:
        # Reasons 0 and 1 both imply a complete, well-formed head packet;
        # 1 only rejects the stochastic certificate. Never reuse force,
        # malformed, or unproven head rows.
        usable=good|((tl.load(Reason+r)==1)&~tl.load(Force)&tl.load(Enabled))
        force_sampler=tl.load(ForceSampler+r)&tl.load(Enabled)
    tl.store(Ready+r,False)
    if usable:
        i=tl.arange(0,B)
        token=tl.load(Keys+r*C+i,i<C,N)
        raw=tl.load(Raw+r*C+i,i<C,-float('inf'))
        z=tl.load(Scaled+r*C+i,i<C,-float('inf'))
        kth=tl.load(KThreshold+r)
        pth=tl.load(PThreshold+r)
        tie_limit=tl.load(TieLimit+r)
        keep=(i<C)&(token>=0)&(token<N)&(z>=kth)&(z>-float('inf'))
        count=tl.sum(keep.to(tl.int32),0)
        if (count>0)&(count<=Q):
            out=tl.cumsum(keep.to(tl.int32),0)-1
            j=tl.arange(0,QB)
            tl.store(PK+r*Q+j,N,(j>=count)&(j<Q))
            tl.store(PR+r*Q+j,-float('inf'),(j>=count)&(j<Q))
            tl.store(PS+r*Q+j,-float('inf'),(j>=count)&(j<Q))
            tl.store(PK+r*Q+out,token,keep)
            tl.store(PR+r*Q+out,raw,keep)
            # Preserve every raw Kth tie for native debug/materialization,
            # but compute the real stochastic distribution on exactly the
            # selected original IDs for a native exact-K backend.
            chosen=(z>kth)|((z==kth)&(token<=tie_limit))
            tl.store(PS+r*Q+out,tl.where(good&(z>=pth)&chosen,z,-float('inf')),keep)
            tl.store(Ready+r,good&~force_sampler)
            if Available is not None:
                tl.store(Available+r,tl.load(Enabled))
                # For a forced sampler-rescue qualification, exercise the
                # native top-k/top-p filter rather than the prefiltered route.
                tl.store(Filtered+r,good&~force_sampler)


def claim_compact(path,keys,raw,cap,done):
    q=path.spec_packet_cap
    _pack[(path.m,)](keys,raw,path.spec_scaled[cap],path.spec_k_threshold,
        path.spec_threshold,path.spec_k_tie_limit,path.spec_good,path.spec_packet_keys,path.spec_packet_raw,
        path.spec_packet_scaled,path.spec_packet_good,path.n,cap,tr.next_power_of_2(cap),
        q,tr.next_power_of_2(q),Reason=path.spec_reason,Force=path.force,
        Available=path.spec_packet_available,Filtered=path.spec_packet_filtered,
        Enabled=path.spec_sampler_rescue_enabled,ForceSampler=path.spec_force_sampler,num_warps=4)
    compact_verify(path.spec_packet_keys,path.spec_packet_scaled,path.spec_next_draft,
        path.spec_seeds,path.spec_positions,path.spec_temperature,path.spec_packet_good,
        path.n,path.fp64,out=(path.spec_accept,path.spec_token,path.spec_certain))
    claimed=path.spec_packet_good&path.spec_certain
    done.logical_or_(claimed)


def native_filter_caches(native_filter):
    """Discover Python-side scratch caches used by the installed filter."""
    import types
    root=getattr(native_filter,'__globals__',{})
    scopes=[root]
    scanned=set()
    seen=set()
    # vLLM versions differ: some import the Triton function directly,
    # others import the entire topk_topp_triton module.
    while scopes:
        namespace=scopes.pop()
        if id(namespace) in scanned:continue
        scanned.add(id(namespace))
        for name,obj in namespace.items():
            upper=name.upper()
            if (name.startswith('_') and any(word in upper for word in
                    ('CACHE','WORKSPACE','BUFFER','SCRATCH','TABLE'))
                    and isinstance(obj,(dict,list,tuple,torch.Tensor)) and id(obj) not in seen):
                seen.add(id(obj))
                yield obj
            module=getattr(obj,'__module__','') or ''
            if isinstance(obj,types.ModuleType):
                if obj.__name__.startswith('vllm.v1.sample.ops.topk_topp'):
                    scopes.append(vars(obj))
            elif isinstance(obj,types.FunctionType) and module.startswith('vllm.v1.sample.ops.topk_topp'):
                scopes.append(obj.__globals__)


def retain_filter_workspace(owner,native_filter):
    # vLLM's _TRITON_BUFFER_CACHE / _TRITON_SPLIT_CACHE may replace
    # tensors when a larger shape runs. CUDA Graph records raw addresses,
    # not Python ownership. Retain the *leaf tensors*, not only a mutable
    # cache dictionary, so later resize/clear cannot free their storage.
    if owner is None:return
    refs=owner.spec_filter_buffers
    seen=set()
    def visit(value):
        if id(value) in seen:return
        seen.add(id(value))
        if isinstance(value,torch.Tensor):
            refs[id(value)]=value
        elif isinstance(value,dict):
            for child in value.values():visit(child)
        elif isinstance(value,(list,tuple)):
            for child in value:visit(child)
    for cache in native_filter_caches(native_filter):visit(cache)


def filter_dense(raw,k,p,temp,*,owner=None):
    z=raw.float()
    mapping=torch.arange(raw.shape[0],device=raw.device,dtype=torch.int32)
    apply_temperature(z,mapping,temp)
    return filter_scaled(z,k,p,owner=owner)


def filter_scaled(z,k,p,*,owner=None):
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
    retain_filter_workspace(owner,apply_top_k_top_p)
    result=apply_top_k_top_p(z,k,p)
    retain_filter_workspace(owner,apply_top_k_top_p)
    return result


def native_row_results(raw,k,p,temp,draft,seeds,pos,fp64,*,owner=None):
    """Each row becomes a one-draft synthetic request to the upstream kernel.

    The second row is a dummy bonus; if accepted, only the first (draft) token
    is needed. For a real bonus or placeholder use draft=-1. On rejection the
    native residual draw sees exactly the original seed, position and logits.
    """
    z=filter_dense(raw,k,p,temp,owner=owner)
    return native_filtered_row_results(z,temp,draft,seeds,pos,fp64)


def native_filtered_row_results(z,temp,draft,seeds,pos,fp64):
    """Same native reduction and RNG, with already-filtered logits."""
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample
    q=z.shape[0];dev=z.device
    # Avoid a second full-vocab copy where possible; the upstream API expects
    # one row per position even though the dummy bonus result is discarded.
    both=z.repeat_interleave(2,dim=0)
    ds=torch.zeros(2*q,device=dev,dtype=torch.int64)
    ds[1::2]=draft
    req=torch.arange(q,device=dev,dtype=torch.int32)
    cu=torch.arange(0,2*q+1,2,device=dev,dtype=torch.int32)
    local=torch.arange(2,device=dev,dtype=torch.int32).repeat(q)
    positions=torch.stack((pos,pos+1),dim=1).reshape(-1)
    sampled,count=rejection_sample(both,None,ds,cu,positions,req,req.repeat_interleave(2),
        local,temp,seeds,1,use_fp64=fp64)
    return count==2,sampled[:,0].contiguous()


@tr.jit
def _scatter_results(Ids,Count,Small,Accept,Token,OA,OT,Q:tl.constexpr,B:tl.constexpr):
    i=tl.arange(0,B)
    active=(i<Q)&(i<tl.load(Count))&tl.load(Small)
    row=tl.load(Ids+i,active,0)
    tl.store(OA+row,tl.load(Accept+i,active,False),active)
    tl.store(OT+row,tl.load(Token+i,active,-1),active)


def dense_rescue(path,raw,ids,count,small):
    accept,token=native_row_results(raw,path.spec_k[ids],path.spec_p[ids],
        path.spec_temperature[ids],path.spec_next_draft[ids],path.spec_seeds[ids],
        path.spec_positions[ids],path.fp64,owner=path)
    q=raw.shape[0]
    _scatter_results[(1,)](ids,count,small,accept,token,path.spec_accept,path.spec_token,
        q,tr.next_power_of_2(q),num_warps=1)


def full_rescue(path,raw,done):
    accept,token=native_row_results(raw,path.spec_k,path.spec_p,path.spec_temperature,
        path.spec_next_draft,path.spec_seeds,path.spec_positions,path.fp64,owner=path)
    path.spec_accept.copy_(torch.where(done,path.spec_accept,accept))
    path.spec_token.copy_(torch.where(done,path.spec_token,token))


def materialize(path):
    # Qualification/shadow only. The timed path never expands good rows.
    from lighthead.sampling.kernels import scatter
    dense=torch.full_like(path.y,-torch.inf)
    q=path.spec_packet_cap
    scatter[(tr.cdiv(q,128),path.m)](path.spec_packet_keys,path.spec_packet_raw,
        dense,path.n,q,128,num_warps=4)
    result=torch.where(path.spec_done[:,None],dense,path.y)
    active=torch.arange(path.m,device=path.x.device)<path.spec_actual_m
    return torch.where(active[:,None],result,result[:1])


def materialize_filtered(path,fallback_filtered):
    """Debug only: the ACTUAL compact top-p support, not a second filter."""
    from lighthead.sampling.kernels import scatter
    n=path.n
    q=path.spec_packet_cap
    out=torch.full((path.m,n),-torch.inf,device=path.x.device,dtype=torch.float32)
    scatter[(tr.cdiv(q,128),path.m)](path.spec_packet_keys,path.spec_packet_scaled,
        out,n,q,128,num_warps=4)
    rows=fallback_filtered.shape[0]
    return torch.where(path.spec_done[:rows,None],out[:rows],fallback_filtered)


def results_issue(path,raw):
    """Check the actual-M compact output against actual-M native row results.

    A padded graph may expose Q rows, but native stock must run with M rows
    and all request/RNG metadata must be sliced consistently to M. The
    fallback projection is materialized and filtered at M, never at Q.
    """
    rows=int(path.spec_actual_m.item())
    if not 0<rows<=path.m or raw.ndim!=2 or raw.shape[0]<rows or raw.shape[1]!=path.n:
        return 'actual-M raw shape'
    raw=raw[:rows].contiguous()
    k,p,temp=(path.spec_k[:rows],path.spec_p[:rows],path.spec_temperature[:rows])
    draft,seeds,pos=(path.spec_next_draft[:rows],path.spec_seeds[:rows],path.spec_positions[:rows])
    accept,token=native_row_results(raw,k,p,temp,draft,seeds,pos,path.fp64)
    a=path.spec_accept[:rows];t=path.spec_token[:rows]
    stock=filter_dense(raw,k,p,temp)
    projected=filter_dense(materialize(path)[:rows].contiguous(),k,p,temp)
    actual=materialize_filtered(path,projected)
    if not torch.equal(stock,actual):return 'compact filtered support or values'
    if not torch.equal(a,accept):return 'compact accept/reject'
    if not torch.equal(t[~a],token[~a]):return 'compact correction token'
    return None


def check_results(path,raw):
    return results_issue(path,raw) is None
