"""TP2 query-local fused short-list, tiled long-list and dense rescue."""
import torch
import torch.nn.functional as F
import triton as tr
import triton.language as tl

from lighthead.integration.defaults import TP2_QUERY_MODES
from lighthead.kernels.direct_rescore import terminal_dot
from .path import LocalPath
from .global_threshold import effective_screen_rows
from .wire import wire_dtype
from .query_fallback import _emit, _dense_packet, _plan_sparse, buckets


@tr.jit
def _tiled_terminal(X,Weight,Terminal,Count,RowBad,Packet,Vals,
                    N:tl.constexpr,D:tl.constexpr,S:tl.constexpr,C:tl.constexpr,
                    W:tl.constexpr,BD:tl.constexpr,T:tl.constexpr,CTA:tl.constexpr,ActualM=None):
    row=tl.program_id(1);pid=tl.program_id(0)
    count=tl.load(Count+row)
    real=tl.num_programs(1) if ActualM is None else tl.load(ActualM)
    # Only NONSEED rows need a dot product. Empty CTAs do not read X.
    if (row<real)&(tl.load(Packet+row*(W+1))==0)&(tl.load(RowBad+row)==0)&(count>=0)&(count+S<=C)&(pid*T<count):
        d=tl.arange(0,BD);u=tl.arange(0,T)
        x=tl.load(X+row*D+d,d<D,0).to(tl.float32)
        for start in range(pid*T,count,CTA*T):
            slot=start+u
            _,_,z=terminal_dot(Weight,Terminal,row,slot,count,x,d,N,D)
            tl.store(Vals+row*C+slot,z,slot<count)


@tr.jit
def _list_keys(Seed,Terminal,Mask,row,j,count,N:tl.constexpr,S:tl.constexpr):
    a=j<S;b=(j>=S)&(j<S+count)
    seed=tl.load(Seed+row*S+j,a,-1).to(tl.int32)
    terminal=tl.load(Terminal+row*N+j-S,b,-1).to(tl.int32)
    ids=tl.where(a,seed,terminal)
    active=a|b
    valid=active&(ids>=0)&(ids<N)
    keep=valid&tl.load(Mask+row*N+ids,valid,False)
    return tl.where(keep,ids,tl.where(active,-1,N)),active


@tr.jit
def _pack_tiled_list(Seed,SeedValues,Terminal,Mask,V,K,Packet,row,count,
                     N:tl.constexpr,S:tl.constexpr,C:tl.constexpr,W:tl.constexpr,
                     RANK:tl.constexpr,B:tl.constexpr,DT:tl.constexpr=tl.float16):
    j=tl.arange(0,B)
    keys,active=_list_keys(Seed,Terminal,Mask,row,j,count,N,S)
    sv=tl.load(SeedValues+row*S+j,j<S,0.)
    z=tl.load(V+row*C+j-S,(j>=S)&(j<S+count),0.)
    _emit(Packet,row,keys,tl.where(j<S,sv,z),active,tl.load(K+row),2,N,W,RANK,B,DT)


@tr.jit
def _tiled_packet(Seed,SeedValues,Terminal,Mask,V,Count,RowBad,K,Packet,
                  N:tl.constexpr,S:tl.constexpr,C:tl.constexpr,W:tl.constexpr,
                  RANK:tl.constexpr,B:tl.constexpr,SMALL_B:tl.constexpr,DT:tl.constexpr=tl.float16,ActualM=None):
    row=tl.program_id(0);count=tl.load(Count+row)
    real=tl.num_programs(0) if ActualM is None else tl.load(ActualM)
    if (row<real)&(tl.load(Packet+row*(W+1))==0)&(tl.load(RowBad+row)==0)&(count>=0)&(count+S<=C):
        # Qwen-style lists are usually around 32..64 including seeds. Avoid
        # sorting 512 slots in the common case; large lists remain complete.
        if count+S<=SMALL_B:
            _pack_tiled_list(Seed,SeedValues,Terminal,Mask,V,K,Packet,row,count,N,S,C,W,RANK,SMALL_B,DT)
        else:
            _pack_tiled_list(Seed,SeedValues,Terminal,Mask,V,K,Packet,row,count,N,S,C,W,RANK,B,DT)


@tr.jit
def _fused_short(X,Weight,Seed,SeedValues,Terminal,Mask,Count,RowBad,K,Force,Packet,
                 N:tl.constexpr,D:tl.constexpr,S:tl.constexpr,C:tl.constexpr,
                 W:tl.constexpr,RANK:tl.constexpr,BD:tl.constexpr,T:tl.constexpr,B:tl.constexpr,DT:tl.constexpr=tl.float16,ActualM=None):
    row=tl.program_id(0);count=tl.load(Count+row)
    real=tl.num_programs(0) if ActualM is None else tl.load(ActualM)
    if (row<real)&(tl.load(Packet+row*(W+1))==0)&(tl.load(RowBad+row)==0)&(count>=0)&(count<=T)&(count+S<=C)&~tl.load(Force):
        u=tl.arange(0,T);d=tl.arange(0,BD);j=tl.arange(0,B)
        dots=tl.full((T,),0.,tl.float32)
        if count>0:
            x=tl.load(X+row*D+d,d<D,0).to(tl.float32)
            _,_,dots=terminal_dot(Weight,Terminal,row,u,count,x,d,N,D)
        keys,active=_list_keys(Seed,Terminal,Mask,row,j,count,N,S)
        sv=tl.load(SeedValues+row*S+j,j<S,0.)
        # Merge into the seed slots without a global intermediate or a
        # second kernel. Use a selection reduction, not an approximate sum
        # of candidate scores.
        z=tl.sum(tl.where(j[:,None]==(S+u[None,:]),dots[None,:],0.),axis=1)
        _emit(Packet,row,keys,tl.where(j<S,sv,z),active,tl.load(K+row),4,N,W,RANK,B,DT)


@tr.jit
def _plan_dense_scan(Packet,Force,Rows,Count,Flags,
                     M:tl.constexpr,W:tl.constexpr,B:tl.constexpr,BUCKETS:tl.constexpr,ActualM=None):
    r=tl.arange(0,B)
    real=M if ActualM is None else tl.load(ActualM)
    missing=(r<real)&(tl.load(Packet+r*(W+1),r<M,1)==0)
    count=tl.sum(missing.to(tl.int32),0)
    # Exclusive row partition by prefix sum instead of a sort. The first
    # count IDs are precisely the missing rows; padding uses real other IDs.
    prefix=tl.cumsum(missing.to(tl.int32),0)
    dest=tl.where(missing,prefix-1,count+r-prefix)
    tl.store(Rows+dest,r,r<M)
    tl.store(Count,count)
    previous=0
    for i in tl.static_range(len(BUCKETS)):
        b=BUCKETS[i]
        tl.store(Flags+i,(count>previous)&(count<=b)&~tl.load(Force))
        previous=b


@tr.jit
def _finish_query(Packet,Force,Count,Terminal,RowBad,Route,Stats, M:tl.constexpr,W:tl.constexpr,B:tl.constexpr,ActualM=None):
    r=tl.arange(0,B)
    real=M if ActualM is None else tl.load(ActualM)
    status=tl.load(Packet+r*(W+1),r<M,1)
    force=tl.load(Force)
    good=(tl.sum(((r<real)&((status<=0)|(status==3)|(status>4))).to(tl.int32),0)==0)&~force
    # Internal status 4 records the fused route, then normalize to the
    # existing status 2 before the NCCL wire. No extra packet words.
    tl.store(Packet+r*(W+1),tl.where(force,0,tl.where(status==4,2,status)),r<M)
    tl.store(Route,good.to(tl.int32))
    tl.store(Stats,tl.load(Stats)+1)
    tl.store(Stats+1,tl.load(Stats+1)+good.to(tl.int64))
    # Direct path deliberately does not measure a packed union.
    count=tl.load(Count).to(tl.int64)
    tl.store(Stats+2,tl.load(Stats+2)+tl.maximum(count,0))
    active=(r<real)&~force
    terminal=tl.load(Terminal+r,r<M,0)
    valid=active&(tl.load(RowBad+r,r<M,1)==0)&(terminal>=0)
    tl.store(Stats+3,tl.load(Stats+3)+tl.sum((active&(status==4)).to(tl.int64),0))
    tl.store(Stats+4,tl.load(Stats+4)+tl.sum((active&(status==2)).to(tl.int64),0))
    tl.store(Stats+5,tl.load(Stats+5)+tl.sum(tl.where(valid,terminal,0).to(tl.int64),0))
    tl.store(Stats+6,tl.load(Stats+6)+tl.sum(valid.to(tl.int64),0))
    tl.store(Stats+7,tl.load(Stats+7)+tl.sum(active.to(tl.int64),0))


class OptimizedQueryFallbackPath(LocalPath):
    def __init__(self,head,x,native,cap,seed_count,stock,*,rank,dynamic,query_mode,profile=False,seed_mode='native',dense_backends=None,dense_topk_triton=False):
        if query_mode not in TP2_QUERY_MODES:
            raise ValueError('unknown optimized query path')
        super().__init__(head,x,native,cap,seed_count,stock,rank=rank,
                         packet_width=seed_count,graph=False,dynamic=dynamic)
        # Fixed at capture, never switch a graph's projection after admission.
        self.dense_backends=dict(dense_backends or {})
        self.dense_topk_triton=bool(dense_topk_triton)
        self.fixed_k=torch.full((self.m,),head.sample_k,device=x.device,dtype=torch.int32)
        self.rescue_cap=min(self.n,max(512,seed_count))
        self.row_fallback=True
        self.actual_m=None
        self.screen_actual_m=torch.full((),self.m,device=x.device,dtype=torch.int32)
        self.query_events=[torch.cuda.Event(enable_timing=True,external=True) for _ in range(4)] if profile else None
        if seed_mode not in ('native','rowwise','rowwise_splitk'):raise ValueError('unknown seed projection')
        self.seed_mode=seed_mode
        self.seed_events=[torch.cuda.Event(enable_timing=True,external=True) for _ in range(3)] if profile else None
        self.query_mode=query_mode
        self.global_threshold=query_mode=='direct_fused_global'
        if self.global_threshold and seed_mode!='native':
            raise ValueError('global threshold requires native seed projection')
        self.threshold_group=None
        self.head_events=[torch.cuda.Event(enable_timing=True,external=True) for _ in range(6)] if profile else None
        self.no_union_count=torch.full((1,),-1,device=self.x.device,dtype=torch.int32)
        # Fixed design parameters, not an autotune. Limit the live tile
        # to <=16K FP32 elements for usual hidden dimensions.
        bd=tr.next_power_of_2(self.d)
        self.tile=min(4,max(1,16384//bd))
        self.short_tile=min(8,max(1,16384//bd))
        self.tile_ctas=8
        self.stats=torch.zeros(8,device=self.x.device,dtype=torch.int64)
        self.union_events=[torch.cuda.Event(enable_timing=True,external=True) for _ in range(2)] if profile else None

    def reduce_threshold(self,t,bad):
        # Called only in the unconditional portion of the composite graph,
        # never inside a CUDA IF or a rank-dependent predicate.
        from .global_threshold import share_cutoff
        share_cutoff(t,bad,self.force,self.threshold_group,actual_m=self.actual_m,
                     diagnostic_local=getattr(self,"diagnostic_local_threshold",False))

    def execute(self,if_body,warm=False):
        h,x,m,n=self.head,self.x,self.m,self.n
        w=self.packet_cap;dev=x.device
        k=self.runtime_k if self.dynamic else self.fixed_k
        # Only the head kernels see zero rows on local force/bypass. The
        # shared cutoff still executes MAX unconditionally (force sends
        # -inf), and the composite graph retains its real-M wire metadata.
        # Existing candidate counters are initialized on every replay, so
        # this also prevents stale candidate counts in timed diagnostics.
        effective_screen_rows[(1,)](self.force,self.screen_actual_m,m,self.actual_m,num_warps=1)
        s=h.candidates_dynamic(x,self.seed_cap,self.seed_count,rowwise=True,
                               runtime_k=k if self.dynamic else None,
                               max_k=self.seed_count,if_body=if_body,seed_mode=self.seed_mode,seed_events=self.seed_events,
                               head_events=self.head_events,profile_counts=self.head_events is not None,
                               threshold_reduce=self.reduce_threshold if self.global_threshold else None,actual_m=self.screen_actual_m)
        self.state=s;row_bad=s['bad'];self.bad=row_bad
        packet=torch.zeros((m,w+1),device=dev,dtype=torch.int64)
        mb=tr.next_power_of_2(m);bd=tr.next_power_of_2(self.d)
        rc=self.rescue_cap
        # Query-local rescore skips the vocabulary-wide union.
        if self.union_events:self.union_events[0].record()
        ct=self.no_union_count
        self.packed_count=ct
        if self.union_events:self.union_events[1].record()
        if self.query_events:self.query_events[0].record()
        if self.query_events:self.query_events[1].record()

        # Short lists fuse dot products and packet construction.
        t=self.short_tile
        _fused_short[(m,)](x,h.w,s['seed'],s['seed_values'],s['terminal_ids'],
            s['mask'],s['terminal'],row_bad,k,self.force,packet,n,self.d,
            self.seed_count,rc,w,self.rank,bd,t,tr.next_power_of_2(self.seed_count+t),DT=wire_dtype(x.dtype),ActualM=self.actual_m,
            num_warps=8 if bd*t>=8192 else 4,enable_fp_fusion=False)

        def tiled():
            # Seed scores already exist. Store ONLY nonseed results and
            # load original token IDs from the terminal list during packing.
            vals=torch.empty((m,rc),device=dev,dtype=torch.float32)
            t=self.tile;cta=min(self.tile_ctas,tr.cdiv(rc,t))
            _tiled_terminal[(cta,m)](x,h.w,s['terminal_ids'],s['terminal'],row_bad,
                packet,vals,n,self.d,self.seed_count,rc,w,bd,t,cta,ActualM=self.actual_m,
                num_warps=8 if bd*t>=8192 else 4,enable_fp_fusion=False)
            _tiled_packet[(m,)](s['seed'],s['seed_values'],s['terminal_ids'],s['mask'],
                vals,s['terminal'],row_bad,k,packet,n,self.seed_count,rc,w,self.rank,
                tr.next_power_of_2(rc),min(tr.next_power_of_2(rc),max(64,tr.next_power_of_2(self.seed_count+8))),DT=wire_dtype(x.dtype),ActualM=self.actual_m,num_warps=4)
        flag=torch.empty((),device=dev,dtype=torch.bool)
        _plan_sparse[(1,)](packet,row_bad,s['counts'],self.force,flag,m,w,rc,mb,ActualM=self.actual_m,num_warps=1)
        if_body(flag,tiled)
        if self.query_events:self.query_events[2].record()

        bs=buckets(m)
        count=torch.empty(1,device=dev,dtype=torch.int32)
        rows=torch.empty(m,device=dev,dtype=torch.int64)
        flags=torch.empty(len(bs),device=dev,dtype=torch.bool)
        _plan_dense_scan[(1,)](packet,self.force,rows,count,flags,m,w,mb,tuple(bs),ActualM=self.actual_m,num_warps=1)
        for i,b in enumerate(bs):
            def dense(b=b):
                rr=rows[:b]
                xx=x.index_select(0,rr)
                backend=self.dense_backends.get(b)
                component=getattr(self,'diagnostic_dense_component',None)
                # Stock-only, first disabled replay: changes child topology,
                # not inference. Every recorded IF predicate must be false.
                if component=='post':
                    z=torch.zeros((b,h.w.shape[0]),device=x.device,dtype=x.dtype)
                else:
                    z=backend.full_linear(xx,h.w) if backend is not None else F.linear(xx,h.w)
                if component=='gemm':return
                valid=torch.isfinite(z).all(dim=1)
                if component=='no_topk':
                    vals=z[:,:w].contiguous()
                    idx=torch.arange(w,device=x.device,dtype=torch.int64).expand(b,-1).contiguous()
                elif self.dense_topk_triton:
                    from lighthead.native.lt_backend.dense_topk import dense_topk
                    vals,idx=dense_topk(z,w)
                else:
                    vals,idx=z.topk(w,dim=1)
                _dense_packet[(b,)](idx,vals,valid,rr,count,k,packet,n,w,self.rank,tr.next_power_of_2(w),DT=wire_dtype(x.dtype),num_warps=4)
            if_body(flags[i],dense)
        if self.query_events:self.query_events[3].record()
        _finish_query[(1,)](packet,self.force,ct,s['terminal'],row_bad,self.route,self.stats,m,w,mb,ActualM=self.actual_m,num_warps=1)
        self.y=packet
        return packet
