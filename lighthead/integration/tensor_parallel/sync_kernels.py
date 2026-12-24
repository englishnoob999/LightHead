"""GPU metadata codec; no GEMM changes. The gather remains outside IF nodes."""
import torch
import triton as tr
import triton.language as tl

@tr.jit
def attach(Packet, Seeds, Mapping, Positions, Indices, Out, Enabled,
           M:tl.constexpr, K:tl.constexpr, B:tl.constexpr, HAS_ENABLED:tl.constexpr, PK=None, PP=None, PT=None, DYNAMIC:tl.constexpr=False, ActualM=None):
    r=tl.program_id(0);j=tl.arange(0,B);w=K+4+(3 if DYNAMIC else 0)
    active=r<M
    if HAS_ENABLED:active=active&tl.load(Enabled)
    real=M if ActualM is None else tl.load(ActualM)
    # Real rows keep their own packets. Padded rows use a valid real packet
    # rather than uninitialized/skipped screening output.
    source=tl.where(r<real,r,0)
    v=tl.load(Packet+source*(K+1)+j,active&(j<=K),0)
    req=tl.load(Mapping+r,active,0).to(tl.int64)
    idx=tl.load(Indices+r,active,0).to(tl.int64)
    seed=tl.load(Seeds+req,active,0).to(tl.int64)
    pos=tl.load(Positions+idx,active,0).to(tl.int64)
    v=tl.where(j==K+1,tl.where(active,real,0),v)
    v=tl.where(j==K+2,seed,v);v=tl.where(j==K+3,pos,v)
    if DYNAMIC:
        k=tl.load(PK+r,active,0).to(tl.int64)
        p=tl.load(PP+r,active,0.).to(tl.int32,bitcast=True).to(tl.int64)
        t=tl.load(PT+r,active,0.).to(tl.int32,bitcast=True).to(tl.int64)
        v=tl.where(j==K+4,k,tl.where(j==K+5,p,tl.where(j==K+6,t,v)))
    tl.store(Out+r*w+j,v,j<w)

@tr.jit
def unpack(Packet,Keys,Values,Seeds,Pos,Bad,NotReady,
           N:tl.constexpr,K:tl.constexpr,M:tl.constexpr,B:tl.constexpr,RANK_MAJOR:tl.constexpr,TOPK:tl.constexpr,ALLOW_PAD:tl.constexpr,DYNAMIC:tl.constexpr=False, RowKind=None, QUERY:tl.constexpr=False,DT:tl.constexpr=tl.float16,ActualM=None):
    r=tl.program_id(0);j=tl.arange(0,B);w=K+4+(3 if DYNAMIC else 0)
    if RANK_MAJOR:
        base=Packet+r*w;rank_stride=M*w
    else:
        base=Packet+r*2*w;rank_stride=w
    m0=tl.load(base+K+1);m1=tl.load(base+rank_stride+K+1)
    s0=tl.load(base+K+2);s1=tl.load(base+rank_stride+K+2)
    p0=tl.load(base+K+3);p1=tl.load(base+rank_stride+K+3)
    real=M if ActualM is None else tl.load(ActualM)
    ready=(real>=1)&(real<=M)&(m0==real)&(m1==real)&(s0==s1)&(p0==p1)
    if DYNAMIC:
        required=tl.load(base+K+4).to(tl.int32)
        ready=ready&(required>=1)&(required<=K)
        for field in tl.static_range(4,7):
            ready=ready&(tl.load(base+K+field)==tl.load(base+rank_stride+K+field))
    else:required=TOPK
    if ~ready:tl.atomic_or(NotReady,1,sem='relaxed')
    tl.store(Seeds+r,s0);tl.store(Pos+r,p0)
    rnk=j//K;slot=j%K;active=j<2*K
    status=tl.load(base+rnk*rank_stride,active,0)
    q=tl.load(base+rnk*rank_stride+slot+1,active,0)
    key=q>>16;v=(q&65535).to(tl.int16).to(DT,bitcast=True).to(tl.float32)
    # Full/support wires may contain sentinel padding, but each shard must
    # still contain at least TOPK valid candidates.
    valid=(key>=rnk*(N//2))&(key<(rnk+1)*(N//2))&(tl.abs(v)<float('inf'))
    if QUERY:
        status_ok=(status>=1)&(status<=3)
        kind=tl.max(tl.where(active,status,0),0)
        tl.store(RowKind+r,kind.to(tl.int32))
    else:status_ok=status==1
    if ALLOW_PAD:
        pad=(key==N)&(v==-float('inf'))
        wellformed=(tl.sum((active&(rnk==0)&valid).to(tl.int32),0)>=required)&(tl.sum((active&(rnk==1)&valid).to(tl.int32),0)>=required)&(tl.sum((active&((~status_ok)|~(valid|pad))).to(tl.int32),0)==0)
    else:
        wellformed=tl.sum((active&((~status_ok)|~valid)).to(tl.int32),0)==0
    if (~ready)|~wellformed:
        tl.atomic_or(Bad,1,sem='relaxed')
    tl.store(Keys+r*2*K+j,tl.where(valid,key,N).to(tl.int32),active)
    tl.store(Values+r*2*K+j,tl.where(valid,v,-float('inf')),active)


def attach_metadata(packet,seeds,mapping,positions,indices,out,enabled=None,params=None,actual_m=None):
    m,width=packet.shape;k=width-1;w=k+4+(3 if params is not None else 0)
    if out.shape[1]!=w or out.shape[0]<m:raise ValueError('sync wire shape')
    extra=(*params,True) if params is not None else ()
    attach[(out.shape[0],)](packet,seeds,mapping,positions,indices,out,packet if enabled is None else enabled,m,k,tr.next_power_of_2(w),enabled is not None,*extra,ActualM=actual_m,num_warps=1)
    return out


def decode_sync(packet,keys,values,seeds,pos,n,k,rank_major=False,topk=None,allow_pad=False,params=None,row_kind=None,dtype=torch.float16,actual_m=None):
    from .wire import wire_dtype
    m=keys.shape[0];w=k+4+(3 if params is not None else 0)
    if rank_major and tuple(packet.shape)!=(2*m,w):raise ValueError('rank-major packet geometry')
    bad=torch.zeros((),device=packet.device,dtype=torch.int32)
    not_ready=torch.zeros_like(bad)
    unpack[(m,)](packet,keys,values,seeds,pos,bad,not_ready,n,k,m,tr.next_power_of_2(2*k),rank_major,k if topk is None else topk,allow_pad,params is not None,row_kind if row_kind is not None else bad,row_kind is not None,DT=wire_dtype(dtype),ActualM=actual_m,num_warps=4)
    return bad==0,not_ready==0


@tr.jit
def select_route(HeadGood,Good,Reason,Route,M:tl.constexpr,B:tl.constexpr):
    i=tl.arange(0,B)
    head=tl.load(HeadGood)
    good=tl.load(Good+i,i<M,True)
    reason=tl.load(Reason+i,i<M,0)
    malformed=tl.sum(((i<M)&(reason==4)).to(tl.int32),0)>0
    accepted=tl.sum(((i<M)&~good).to(tl.int32),0)==0
    route=tl.where(~head,3,tl.where(malformed,4,tl.where(accepted,0,2)))
    tl.store(Route,route)

@tr.jit
def pack_decision(Ready,Route,LocalRoute,Union,Out):
    tl.store(Out,tl.load(Ready).to(tl.int32))
    tl.store(Out+1,tl.load(Route).to(tl.int32))
    tl.store(Out+2,tl.load(LocalRoute).to(tl.int32))
    tl.store(Out+3,tl.load(Union).to(tl.int32))

def decision(ready,route,local_route,union,out):
    pack_decision[(1,)](ready,route,local_route,union,out,num_warps=1)
    return out

@tr.jit
def _query_counts(Kind, Retry, Out, M:tl.constexpr,B:tl.constexpr):
    r=tl.arange(0,B);kind=tl.load(Kind+r,r<M,0)
    retry=tl.load(Retry+r,r<M,False)
    for i in tl.static_range(1,4):
        tl.store(Out+3+i,tl.sum(((r<M)&(kind==i)).to(tl.int32),0))
    tl.store(Out+7,tl.sum(retry.to(tl.int32),0))

def query_counts(kind,retry,out):
    _query_counts[(1,)](kind,retry,out,kind.numel(),tr.next_power_of_2(kind.numel()),num_warps=1)

@tr.jit
def _query_sampler_plan(HeadGood,Good,Reason,Retry,Flag,Route,M:tl.constexpr,B:tl.constexpr):
    r=tl.arange(0,B)
    head=tl.load(HeadGood)
    good=tl.load(Good+r,r<M,True)
    reason=tl.load(Reason+r,r<M,0)
    retry=(r<M)&(reason==1)
    malformed=tl.sum(((r<M)&(reason==4)).to(tl.int32),0)>0
    accepted=tl.sum(((r<M)&~(good|retry)).to(tl.int32),0)==0
    tl.store(Retry+r,retry,r<M)
    tl.store(Flag,head&~malformed&accepted&(tl.sum(retry.to(tl.int32),0)>0))
    tl.store(Route,tl.where(~head,3,tl.where(malformed,4,tl.where(accepted,0,2))))

def query_sampler_plan(head,good,reason,retry,flag,route):
    m=reason.numel()
    _query_sampler_plan[(1,)](head,good,reason,retry,flag,route,m,tr.next_power_of_2(m),num_warps=1)


@tr.jit
def _query_decision(Ready,Route,LocalRoute,Union,Kind,Retry,Out,M:tl.constexpr,B:tl.constexpr,ActualM=None):
    tl.store(Out,tl.load(Ready).to(tl.int32))
    tl.store(Out+1,tl.load(Route).to(tl.int32))
    tl.store(Out+2,tl.load(LocalRoute).to(tl.int32))
    tl.store(Out+3,tl.load(Union).to(tl.int32))
    r=tl.arange(0,B);real=M if ActualM is None else tl.load(ActualM)
    active=r<real
    kind=tl.load(Kind+r,active,0)
    retry=tl.load(Retry+r,active,False)
    for i in tl.static_range(1,4):
        tl.store(Out+3+i,tl.sum((active&(kind==i)).to(tl.int32),0))
    tl.store(Out+7,tl.sum(retry.to(tl.int32),0))

def query_decision(ready,route,local_route,union,kind,retry,out,actual_m=None):
    m=kind.numel()
    _query_decision[(1,)](ready,route,local_route,union,kind,retry,out,m,tr.next_power_of_2(m),ActualM=actual_m,num_warps=1)


@tr.jit
def _mark_incomplete(Keys,Values,Kth,Head,Good,Reason,W:tl.constexpr,N:tl.constexpr,B:tl.constexpr,ActualM=None,TieLimit=None,Kind=None,TIE_POLICY:tl.constexpr=0,Incomplete=None,Truncated=None):
    row=tl.program_id(0)
    active=True if ActualM is None else row<tl.load(ActualM)
    uncertain=tl.full((),False,tl.int1)
    truncated=tl.full((),False,tl.int1)
    if active&tl.load(Head)&(tl.load(Reason+row)!=4):
        kth=tl.load(Kth+row)
        j=tl.arange(0,B)
        for rank in tl.static_range(2):
            key=tl.load(Keys+row*2*W+rank*W+j,j<W,N)
            v=tl.load(Values+row*2*W+rank*W+j,j<W,float('inf'))
            valid=(j<W)&(key>=0)&(key<N)&(tl.abs(v)<float('inf'))
            full=tl.sum(valid.to(tl.int32),0)==W
            low=tl.min(tl.where(valid,v,float('inf')),0)
            uncertain_rank=full&(low>=kth)
            truncated=truncated|uncertain_rank
            if TIE_POLICY==1 and TieLimit is not None and Kind is not None:
                # Sparse packets are sorted by (score DESC, original ID ASC)
                # after complete candidate rescore. Thus when their last tied
                # ID is at or beyond the chosen global tie limit, omitted IDs
                # cannot change exact-K support. Dense rescue uses torch.topk
                # (unstable ties); retain the conservative Stock fallback.
                last_id=tl.max(tl.where(valid&(v==low),key,-1),0)
                sorted_packet=tl.load(Kind+row)!=3
                safe_truncation=sorted_packet&(low==kth)&(last_id>=tl.load(TieLimit+row))
                uncertain_rank=uncertain_rank&~safe_truncation
            uncertain=uncertain|uncertain_rank
        if uncertain:
            tl.store(Reason+row,4)
            tl.store(Good+row,False)
    if Incomplete is not None:tl.store(Incomplete+row,uncertain)
    if Truncated is not None:tl.store(Truncated+row,truncated)


def mark_incomplete(keys,values,kth,head,good,reason,width,n,actual_m,*,tie_limit=None,row_kind=None,tie_policy=0,incomplete=None,truncated=None):
    """A shard filled to capacity may omit equal-valued kth ties."""
    _mark_incomplete[(keys.shape[0],)](keys,values,kth,head,good,reason,width,n,tr.next_power_of_2(width),ActualM=actual_m,TieLimit=tie_limit,Kind=row_kind,TIE_POLICY=tie_policy,Incomplete=incomplete,Truncated=truncated,num_warps=1)


@tr.jit
def _plan_sampler_rescue(Retry,Enabled,Ids,Count,Flags,M:tl.constexpr,B:tl.constexpr,SIZES:tl.constexpr):
    r=tl.arange(0,B)
    retry=tl.load(Retry+r,r<M,False)
    enabled=tl.load(Enabled)
    n=tl.sum(retry.to(tl.int32),0)
    ids=tl.sort(tl.where(retry,r,M),descending=False)
    tl.store(Ids+r,tl.where(enabled&(ids<M),ids,0).to(tl.int64),r<M)
    tl.store(Count,tl.where(enabled,n,0))
    prev=0
    for i in tl.static_range(len(SIZES)):
        tl.store(Flags+i,enabled&(n>prev)&(n<=SIZES[i]))
        prev=SIZES[i]


def plan_sampler_rescue(retry,enabled,ids,count,flags,sizes):
    m=retry.numel()
    _plan_sampler_rescue[(1,)](retry,enabled,ids,count,flags,m,tr.next_power_of_2(m),sizes,num_warps=1)


@tr.jit
def _rescue_support_status(Keys,Values,Dense,Active,K,Status,
                           C:tl.constexpr,N:tl.constexpr,B:tl.constexpr,TIE_POLICY:tl.constexpr):
    row=tl.program_id(0)
    status=tl.full((),0,tl.int32)
    if tl.load(Active+row):
        i=tl.arange(0,B)
        keys=tl.load(Keys+row*C+i,i<C,N)
        v=tl.load(Values+row*C+i,i<C,-float('inf')).to(tl.float32)
        valid=(i<C)&(keys>=0)&(keys<N)&(tl.abs(v)<float('inf'))
        filtered=tl.load(Dense+row*N+keys,valid,-float('inf')).to(tl.float32)
        kept=valid&(tl.abs(filtered)<float('inf'))
        nk=tl.sum(kept.to(tl.int32),0)
        low=tl.min(tl.where(kept,v,float('inf')),0)
        high=tl.max(tl.where(valid&~kept,v,-float('inf')),0)
        split_ok=tl.full((),False,tl.int1)
        if TIE_POLICY==1:
            max_kept=tl.max(tl.where(kept&(v==low),keys,-1),0)
            min_dropped=tl.min(tl.where(valid&~kept&(v==low),keys,N),0)
            split_ok=(nk==tl.load(K+row))&(max_kept<min_dropped)
        safe_cut=(low>high)|((low==high)&split_ok)
        changed=tl.sum((kept&(filtered!=v)).to(tl.int32),0)>0
        invalid=tl.sum((valid&~kept&(filtered!=-float('inf'))).to(tl.int32),0)>0
        status=tl.where(changed|invalid,4,tl.where(nk==0,1,tl.where(safe_cut,0,tl.where(low==high,2,3))))
    tl.store(Status+row,status)


def rescue_support_status(keys,values,dense,active,n,k=None,tie_policy=0):
    """0 safe; 1 empty; 2 split tie; 3 nonprefix; 4 modified/nonfinite.

    One Triton CTA per retry row replaces separate gathers, masks and
    reductions. The native filter and correctness rule are unchanged.
    """
    q,c=keys.shape
    out=torch.empty(q,device=keys.device,dtype=torch.int32)
    _rescue_support_status[(q,)](keys,values,dense,active,k if k is not None else active,out,
        c,n,tr.next_power_of_2(c),tie_policy if k is not None else 0,num_warps=4)
    return out


def check_rescue_support(keys,values,dense,active,n,k=None,tie_policy=0):
    return rescue_support_status(keys,values,dense,active,n,k,tie_policy)==0
