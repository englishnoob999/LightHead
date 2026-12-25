"""Row-local stochastic target projection with qualified small-M dense rescue.

Native candidate values, original token IDs and vLLM rejection sampling are
unchanged. Invalid rows never poison the rest of the batch. A bounded rescue
GEMM evaluates only packed failed rows; if its shape cannot reproduce the
stock top-k support, or the number of failed rows exceeds Q, retain the original
M-row dense projection. Multiple qualified Q buckets are opt-in; a flat GPU
planner selects exactly one. No host decisions or nested conditional graph nodes.
"""
import torch
import torch.nn.functional as F
import triton as tr
import triton.language as tl

from lighthead.bounds.directed.kernels import native_rows
from lighthead.bounds.screening.union_dispatch import compact_candidates,select_spec
from lighthead.core.metadata.kernels import pack_union
from .union_rescue import run_grouped_native_rescue
from .spec_sampling import certify_support,topk_equivalent
from .dense_rescue_policy import rescue_buckets


def rescue_sizes(m):
    # Prefer the ordinary serving Q=4 rescue. Larger shapes are tried only
    # when the smaller GEMM does not reproduce the installed stock kernel.
    return [q for q in (4,8,16,32,2,1) if q <= m//2]


def qualify_rescue_sizes(projection, probes,k,*,first_only=False):
    """Empirically compare complete top-k support with full-M stock."""
    m=probes[0].shape[0]
    qualified=[]
    for q in rescue_sizes(m):
        ok=True
        for x in probes:
            stock=projection(x)
            # Nonadjacent rows, reversed order, duplicated padding rows.
            spread=torch.arange(q,device=x.device,dtype=torch.long)*m//q
            for ids in (spread,spread.flip(0),spread[:1].expand(q).contiguous()):
                actual=projection(x.index_select(0,ids))
                expected=stock.index_select(0,ids)
                if not topk_equivalent(expected,actual,k):
                    ok=False;break
            if not ok:break
        if ok:
            qualified.append(q)
            if first_only:break
    return tuple(sorted(qualified))


def qualify_rescue_size(projection, probes,k):
    sizes=qualify_rescue_sizes(projection,probes,k,first_only=True)
    return sizes[0] if sizes else 0


@tr.jit
def _scatter_certified(Keys,Values,Good,Out,N:tl.constexpr,C:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(1)
    if tl.load(Good+row):
        j=tl.program_id(0)*B+tl.arange(0,B)
        ids=tl.load(Keys+row*C+j,j<C,N).to(tl.int64)
        value=tl.load(Values+row*C+j,j<C,-float('inf'))
        tl.store(Out+row*N+ids,value,(j<C)&(ids>=0)&(ids<N))


@tr.jit
def _plan_dense(Done,Force,Ids,Count,Small,Full,Route,Routes,ActualM,
                M:tl.constexpr,Q:tl.constexpr,B:tl.constexpr):
    r=tl.arange(0,B)
    real=tl.load(ActualM)
    active=r<real
    fail=active&~tl.load(Done+r,active,True)
    n=tl.sum(fail.to(tl.int32),0)
    partial=(n>0)&(n<=Q)&~tl.load(Force)
    full=(n>0)&~partial
    if Q>0:
        ordered=tl.sort(tl.where(fail,r,M),descending=False)
        tl.store(Ids+r,tl.where(partial&(ordered<M),ordered,0).to(tl.int64),r<Q)
    tl.store(Count,n)
    tl.store(Small,partial)
    tl.store(Full,full)
    # Classify by physical GEMM work, not merely which rows are overwritten.
    tl.store(Route,tl.where(full,0,tl.where(partial,2,1)))
    tl.atomic_add(Routes+3,(real-n).to(tl.int64),sem='relaxed')
    tl.atomic_add(Routes+4,tl.where(partial,n,0).to(tl.int64),sem='relaxed')
    tl.atomic_add(Routes+5,tl.where(full,n,0).to(tl.int64),sem='relaxed')
    tl.atomic_add(Routes+6,tl.where(full,M,tl.where(partial,Q,0)).to(tl.int64),sem='relaxed')



@tr.jit
def _plan_dense_multi(Done,Force,Ids,Count,Flags,Full,Route,Routes,ActualM,
                      M:tl.constexpr,QS:tl.constexpr,MAXQ:tl.constexpr,B:tl.constexpr):
    r=tl.arange(0,B)
    real=tl.load(ActualM)
    active=r<real
    fail=active&~tl.load(Done+r,active,True)
    n=tl.sum(fail.to(tl.int32),0)
    allowed=(n>0)&~tl.load(Force)
    selected=tl.full((),0,tl.int32)
    for i in tl.static_range(len(QS)):
        use=allowed&(selected==0)&(n<=QS[i])
        tl.store(Flags+i,use)
        selected=tl.where(use,QS[i],selected)
    partial=selected>0
    full=(n>0)&~partial
    ordered=tl.sort(tl.where(fail,r,M),descending=False)
    tl.store(Ids+r,tl.where(partial&(ordered<M),ordered,0).to(tl.int64),r<MAXQ)
    tl.store(Count,n)
    tl.store(Full,full)
    tl.store(Route,tl.where(full,0,tl.where(partial,2,1)))
    tl.atomic_add(Routes+3,(real-n).to(tl.int64),sem='relaxed')
    tl.atomic_add(Routes+4,tl.where(partial,n,0).to(tl.int64),sem='relaxed')
    tl.atomic_add(Routes+5,tl.where(full,n,0).to(tl.int64),sem='relaxed')
    tl.atomic_add(Routes+6,tl.where(full,M,selected).to(tl.int64),sem='relaxed')

@tr.jit
def _scatter_dense(Logits,Ids,Count,Out,N:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(1)
    if i<tl.load(Count):
        col=tl.program_id(0)*B+tl.arange(0,B)
        row=tl.load(Ids+i)
        v=tl.load(Logits+i*N+col,col<N,0)
        tl.store(Out+row*N+col,v,col<N)


@tr.jit
def _copy_full_failed(Logits,Done,Out,N:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(1)
    if ~tl.load(Done+row):
        col=tl.program_id(0)*B+tl.arange(0,B)
        v=tl.load(Logits+row*N+col,col<N,0)
        tl.store(Out+row*N+col,v,col<N)


def finish_dense(path,if_body,done,project):
    m,n=path.m,path.n
    qs=rescue_buckets(path.spec_rescue_q,getattr(path,'spec_rescue_qs',()),m)
    dev=path.x.device
    q=qs[-1] if qs else 0
    ids=torch.zeros(max(1,q),device=dev,dtype=torch.long)
    count=torch.zeros((),device=dev,dtype=torch.int32)
    full=torch.empty((),device=dev,dtype=torch.bool)
    if len(qs)>1:
        flags=torch.empty(len(qs),device=dev,dtype=torch.bool)
        _plan_dense_multi[(1,)](done,path.force,ids,count,flags,full,path.route,
            path.route_counts,path.spec_actual_m,m,qs,q,tr.next_power_of_2(m),num_warps=1)
    else:
        small=torch.empty((),device=dev,dtype=torch.bool)
        _plan_dense[(1,)](done,path.force,ids,count,small,full,path.route,
                          path.route_counts,path.spec_actual_m,m,q,tr.next_power_of_2(m),num_warps=1)
        flags=(small,)
    # Keep the graph-owned count alive for the paired diagnostic and startup
    # qualification. No extra GPU op, nor a readback during timed serving.
    path.spec_dense_count=count
    for i,q in enumerate(qs):
        small=flags[i]
        selected_ids=ids if q==ids.numel() else ids[:q]
        def rescue(q=q,small=small,selected_ids=selected_ids):
            values=project(path.x.index_select(0,selected_ids))
            # Warmup runs every body: bound inactive writes by selected Q.
            safe_count=torch.where(small,count,0)
            _scatter_dense[(tr.cdiv(n,256),q)](values,selected_ids,safe_count,path.y,n,256,num_warps=4)
            if getattr(path,"spec_compact",False):
                from .spec_compact_path import dense_rescue
                dense_rescue(path,values,selected_ids,count,small)
        if_body(small,rescue)
    def dense():
        values=project(path.x)
        _copy_full_failed[(tr.cdiv(n,256),m)](values,done,path.y,n,256,num_warps=4)
        if getattr(path,"spec_compact",False):
            from .spec_compact_path import full_rescue
            full_rescue(path,values,done)
    if_body(full,dense)


def execute_rowwise_sampling(path,if_body,state):
    x,head=path.x,path.head
    m,n,capmax=path.m,path.n,path.capmax
    device=x.device
    row_bad=state['bad']
    # Diagnostic forced rows exercise mixed sparse/dense qualification.
    inactive=torch.arange(m,device=device)>=path.spec_actual_m
    row_bad.bitwise_or_((path.spec_force_rows|inactive).to(row_bad.dtype))
    mask=state['mask']
    done=inactive
    spec_compact=getattr(path,"spec_compact",False)
    if not spec_compact:path.y.fill_(-torch.inf)
    else:
        path.spec_packet_available.zero_()
    ids=torch.empty(capmax,device=device,dtype=torch.int32)
    count=torch.zeros(1,device=device,dtype=torch.int32)
    union_bad=torch.zeros_like(count)
    use_sparse=select_spec(path,state)
    path.used_capacity.zero_()

    if spec_compact and path.spec_direct:
        if path.spec_direct_mode=='exact':
            from .stochastic_direct import direct_pack
        else:
            from .direct_rescore import direct_pack_qualified as direct_pack
        from .spec_compact_path import claim_compact
        dc=path.spec_direct_cap
        direct_bad=torch.empty_like(row_bad)
        emitted=torch.empty_like(state['counts'])
        direct_pack(path,state,if_body,path.spec_direct_keys,path.spec_direct_raw,
                    direct_bad,dc,emitted_count=emitted)
        valid=(direct_bad==0)&~done&~path.force
        certify_support(path,path.spec_direct_keys,path.spec_direct_raw,union_bad,dc,
                        head_good=valid,expected_count=emitted)
        claim_compact(path,path.spec_direct_keys,path.spec_direct_raw,dc,done)
        # done includes initially inactive padded rows. Count real direct
        # claims without testing against the aliased, now-mutated inactive mask.
        direct_rows=done.sum(dtype=torch.int64)-(m-path.spec_actual_m)
        path.spec_direct_count.add_(direct_rows)
        # Completed or reusable direct packets do not enter the Native union.
        row_bad.bitwise_or_((done|path.spec_packet_available).to(row_bad.dtype))
        if getattr(path,'spec_interval_diagnostic',None) is not None:
            # Snapshot just before the Native union is built. A reusable
            # candidate-only sampler packet is NOT a head-rescue row.
            path.spec_interval_pending=(~(done|path.spec_packet_available))&~path.force
            path.spec_interval_union=path.spec_interval_pending&(row_bad==0)


    timing=getattr(path,"spec_timing",None)
    if timing:timing.mark("direct")

    def compact(rows,group):
        compact_candidates(state,ids,count,union_bad,n,m,capmax,use_sparse=use_sparse,
                           actual_m=path.spec_actual_m,rows=rows,group=group,
                           dense_uses_actual_m=False)

    def rescore(cap,rows,group):
        # Preserve the qualified original-M Native descriptor for candidate
        # values. Only rows in this group participate in the certificate.
        values=head.native_linear(x,path.gather(ids,count,cap,union_bad))
        if path.policy=='interval':
            native_rows[(cap,m)](x,head.w,head.wn,state['hn'],ids,count,mask,values,
                row_bad,row_bad,row_bad,n,path.d,cap,head.acc,tr.next_power_of_2(path.d),
                False,True,True,rows,group,num_warps=4,enable_fp_fusion=False)
        keys,raw=path._keys[cap],path._values[cap]
        pack_union[(tr.cdiv(cap,128),m)](ids,count,values,mask,keys,raw,row_bad,
            n,cap,cap,128,ROW_BAD=True,Rows=rows,GROUP=group,num_warps=4)
        head_good=((rows==group)&(row_bad==0)&~done&(union_bad[0]==0)
                   &(count[0]>0)&(count[0]<=cap)&~path.force)
        certify_support(path,keys,raw,union_bad,cap,head_good=head_good,
                        expected_count=state['counts'])
        if spec_compact:
            from .spec_compact_path import claim_compact
            claim_compact(path,keys,raw,cap,done)
        else:
            _scatter_certified[(tr.cdiv(cap,128),m)](keys,raw,path.spec_good,
                                                    path.y,n,cap,128,num_warps=4)
            done.logical_or_(path.spec_good)

    compact(row_bad,0)
    if timing:path.spec_initial_union_count=count.clone()
    path.packed_ids,path.packed_count=ids,count
    run_grouped_native_rescue(path,state,row_bad,count,union_bad,if_body,
                              compact,rescore,path.active_caps,account_capacity=True)

    if timing:timing.mark("native")
    if spec_compact:
        from .spec_sampler_rescue import finish_sampler
        finish_sampler(path,if_body,done)
    if timing:timing.mark("sampler")
    finish_dense(path,if_body,done,lambda h:F.linear(h,head.w))
    if timing:timing.mark("dense")
    path.spec_done=done
    return path.y
