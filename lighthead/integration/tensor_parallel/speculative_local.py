"""TP2 stochastic local projection: row certificates and compact wire packets.

Native union is restricted to unresolved rows. A small qualified local dense
projection rescues failed rows before the collective. Every possible local
top-k tie is retained, including for uneven physical vocabulary shards.
With global pruning the packet is top-k of all retained candidates (including
seeds), which still contains every possible global cutoff tie.
"""
import torch
import triton as tr
import triton.language as tl
from .path import LocalPath
from lighthead.bounds.screening.kernels import union_compact
from lighthead.bounds.screening.sparse_union import compact as sparse_union,select_spec
from lighthead.bounds.directed.kernels import native_rows
from lighthead.core.metadata.kernels import pack_union
from lighthead.native.lt_backend.row_fallback import _plan_rows


@tr.jit
def _pack_rows(Keys,Values,Eligible,Expected,Packet,Force,
               N:tl.constexpr,START:tl.constexpr,VOCAB:tl.constexpr,
               K:tl.constexpr,C:tl.constexpr,W:tl.constexpr,B:tl.constexpr,SCALAR:tl.constexpr=False):
    row=tl.program_id(0)
    # The output is preinitialized to status=0. Never overwrite a valid row
    # with a subsequent Native rescue result (including eager warmup).
    eligible=tl.load(Eligible)==1 if SCALAR else tl.load(Eligible+row)
    forced=tl.full((),False,tl.int1) if Force is None else tl.load(Force)
    if eligible&~forced&(tl.load(Packet+row*(W+1))==0):
        i=tl.arange(0,B)
        ids=tl.load(Keys+row*C+i,i<C,N).to(tl.int32)
        f=tl.load(Values+row*C+i,i<C,-float('inf')).to(tl.float32)
        native=f.to(tl.float16,fp_downcast_rounding='rtne')
        valid=(i<C)&(ids>=0)&(ids<N)&(tl.abs(f)<float('inf'))&(native.to(tl.float32)==f)
        pad=(i<C)&(ids==N)&(f==-float('inf'))
        count=tl.sum(valid.to(tl.int32),0)
        complete=(count>=K)&(tl.sum(((i<C)&~(valid|pad)).to(tl.int32),0)==0)
        if Expected is not None:complete=complete&(count==tl.load(Expected+row))
        if complete:
            # Verify uniqueness independently of the rank-local list builder.
            sorted_ids=tl.sort(tl.where(valid,ids,N),descending=False)
            prev=tl.gather(sorted_ids,tl.maximum(i-1,0),axis=0)
            duplicate=tl.sum(((i>0)&(sorted_ids<N)&(sorted_ids==prev)).to(tl.int32),0)>0
            ranked=tl.sort(tl.where(valid,f,-float('inf')),descending=True)
            kth=tl.max(tl.where(i==K-1,ranked,-float('inf')),0)
            keep=valid&(f>=kth)
            kept=tl.sum(keep.to(tl.int32),0)
            if ~duplicate&(kept>=K)&(kept<=W):
                # Sort only metadata, preserving raw FP16 bits (including -0).
                bits=native.to(tl.int16,bitcast=True).to(tl.int64)&65535
                payload=tl.where(keep,((ids.to(tl.int64)+START)<<16)|bits,(VOCAB<<16)|64512)
                payload=tl.sort(payload,descending=False)
                tl.store(Packet+row*(W+1)+1+i,payload,i<W)
                tl.store(Packet+row*(W+1),1)


@tr.jit
def _finish_dense_packet(Indices,Logits,Finite,Rows,Count,Small,Packet,
                         N:tl.constexpr,START:tl.constexpr,VOCAB:tl.constexpr,
                         K:tl.constexpr,W:tl.constexpr,T:tl.constexpr,B:tl.constexpr):
    slot=tl.program_id(0)
    if tl.load(Small)&(slot<tl.load(Count))&tl.load(Finite+slot):
        row=tl.load(Rows+slot)
        # Never replace an already certified sparse or rescue packet.
        if tl.load(Packet+row*(W+1))!=1:
            # W+1 native topk values prove whether a cutoff tie would overflow.
            i=tl.arange(0,B)
            ids=tl.load(Indices+slot*T+i,i<T,N)
            z=tl.load(Logits+slot*T+i,i<T,-float('inf'))
            kth=tl.load(Logits+slot*T+K-1)
            extra=tl.load(Logits+slot*T+W)
            if (tl.abs(kth)<float('inf'))&(extra<kth):
                keep=(i<W)&(ids>=0)&(ids<N)&(z>=kth)
                bits=z.to(tl.float16).to(tl.int16,bitcast=True).to(tl.int64)&65535
                payload=tl.where(keep,((ids.to(tl.int64)+START)<<16)|bits,(VOCAB<<16)|64512)
                sorted_payload=tl.sort(payload,descending=False)
                tl.store(Packet+row*(W+1)+1+i,sorted_payload,i<W)
                tl.store(Packet+row*(W+1),1)


@tr.jit
def _plan_dense_buckets(Packet,Force,Rows,Count,Flags,Actual,Trace,Last,
                        M:tl.constexpr,W:tl.constexpr,QS:tl.constexpr,B:tl.constexpr):
    i=tl.arange(0,B)
    fail=(i<tl.load(Actual))&(tl.load(Packet+i*(W+1),i<M,1)!=1)
    count=tl.sum(fail.to(tl.int32),0)
    can=(count>0)&~tl.load(Force)
    chosen=tl.full((),False,tl.int1)
    ids=tl.sort(tl.where(fail,i,M),descending=False)
    tl.store(Rows+i,tl.where(ids<M,ids,0).to(tl.int64),i<M)
    tl.store(Count,count)
    tl.store(Last,count)
    tl.store(Last+1,0)
    for j in tl.static_range(len(QS)):
        take=can&~chosen&(count<=QS[j])
        tl.store(Flags+j,take)
        chosen |= take
        if take:tl.store(Last+1,QS[j])
        if Trace is not None:
            tl.atomic_add(Trace+3+j,take.to(tl.int64),sem='relaxed')
    if Trace is not None:
        tl.atomic_add(Trace+2,count.to(tl.int64),sem='relaxed')


@tr.jit
def _plan_full(Packet,Force,Actual,Full,Count,Trace,Last,
               M:tl.constexpr,W:tl.constexpr,TRACE_SLOT:tl.constexpr,B:tl.constexpr):
    i=tl.arange(0,B)
    active=(i<M)&(i<tl.load(Actual))
    fail=active&(tl.load(Packet+i*(W+1),i<M,1)!=1)
    missing=tl.sum(fail.to(tl.int32),0)
    take=(missing>0)&~tl.load(Force)
    tl.store(Full,take)
    tl.store(Count,tl.load(Actual))
    tl.store(Last+2,tl.where(take,missing,0))
    if Trace is not None:
        tl.atomic_add(Trace+TRACE_SLOT,take.to(tl.int64),sem='relaxed')
        tl.atomic_add(Trace+TRACE_SLOT+1,tl.where(take,missing,0).to(tl.int64),sem='relaxed')


class StochasticLocalPath(LocalPath):
    """Only used by the TP2 stochastic target; ordinary TP and TP1 unchanged."""
    def __init__(self,head,x,native,cap,seed_count,stock,policy,*,rank,
                 seed_rows,spec_vocab_start,spec_vocab,rescue_q=0,rescue_sizes=None,direct=True,global_threshold=False):
        self.rescue_sizes=tuple(sorted(set(rescue_sizes if rescue_sizes is not None else ((rescue_q,) if rescue_q else ()))))
        if any(not 0<q<x.shape[0] for q in self.rescue_sizes):raise ValueError('invalid local rescue size')
        self.rescue_q=max(self.rescue_sizes,default=0)
        self.direct=bool(direct)
        self.global_threshold=bool(global_threshold)
        self.threshold_group=None
        # Direct native-qualified point rescore matches TP1 performance
        # mode; stricter interval policy uses the exact interval certificate.
        self.enabled=torch.ones(1,device=x.device,dtype=torch.bool)
        # Off on ordinary benchmark runs; enable for route diagnosis only.
        import os
        self.rescue_state=torch.zeros(3,device=x.device,dtype=torch.int32)
        self.packet_trace=(torch.zeros(6+len(self.rescue_sizes),device=x.device,dtype=torch.int64)
                           if (os.getenv('LIGHTHEAD_TP2_SPEC_DIAGNOSTICS')=='1' or os.getenv('LIGHTHEAD_TP2_SPEC_TIMING')=='1') else None)
        paired=os.getenv('LIGHTHEAD_TP2_SPEC_DEVICE_PROFILE')=='1'
        self.paired_head_events=[torch.cuda.Event(enable_timing=True,external=True) for _ in range(6)] if paired else None
        self.paired_route_events=[torch.cuda.Event(enable_timing=True,external=True) for _ in range(4)] if paired else None
        self.spec_actual_m=torch.full((),x.shape[0],device=x.device,dtype=torch.int32)
        self.screen_actual_m=torch.full((),x.shape[0],device=x.device,dtype=torch.int32) if global_threshold else None
        self.paired_local_cutoff=torch.empty(x.shape[0],device=x.device,dtype=torch.float32) if paired and global_threshold else None
        self.paired_cutoff_events=[torch.cuda.Event(enable_timing=True,external=True) for _ in range(2)] if paired and global_threshold else None
        super().__init__(head,x,native,cap,seed_count,stock,policy,rank=rank,
            dynamic=True,graph=not global_threshold,seed_rows=seed_rows,spec_vocab_start=spec_vocab_start,spec_vocab=spec_vocab)

    def warm_local(self):
        """Compile local kernels before entering any captured collective."""
        if not self.global_threshold or self.threshold_group is not None or self.graph is not None:
            raise RuntimeError('invalid speculative global warmup state')
        side=torch.cuda.Stream(device=self.x.device);side.wait_stream(torch.cuda.current_stream(self.x.device))
        with torch.cuda.stream(side):self.execute(lambda pred,body:body(),warm=True)
        torch.cuda.current_stream(self.x.device).wait_stream(side);torch.cuda.synchronize(self.x.device)

    def capture_global(self,group):
        """Both ranks call in identical order after successful local warmup."""
        import torch.distributed as dist
        from lighthead.integration.graph_runtime.conditional import capture_if
        if not self.global_threshold or self.graph is not None or group is None:
            raise RuntimeError('invalid speculative global capture state')
        if dist.get_world_size(group)!=2 or str(dist.get_backend(group))!='nccl':
            raise RuntimeError('speculative global cutoff needs a dedicated TP2 NCCL group')
        self.threshold_group=group
        side=torch.cuda.Stream(device=self.x.device);side.wait_stream(torch.cuda.current_stream(self.x.device))
        with torch.cuda.stream(side):self.execute(lambda pred,body:body(),warm=True)
        torch.cuda.current_stream(self.x.device).wait_stream(side);torch.cuda.synchronize(self.x.device)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):self.execute(lambda pred,body:capture_if(self.graph,pred,body))
        self.stats.zero_()

    def reduce_threshold(self,t,bad):
        # This hook is called after valid native seed lower bounds but before
        # initial screening, unconditionally even on locally disabled rows.
        # All seeds survive; the global cutoff prunes only nonseeds. Packet
        # construction still has >= K candidates and preserves all global ties.
        if self.paired_local_cutoff is not None:self.paired_local_cutoff.copy_(t)
        if self.paired_cutoff_events is not None:self.paired_cutoff_events[0].record()
        if self.threshold_group is not None:
            from .global_threshold import share_cutoff
            share_cutoff(t,bad,self.force,self.threshold_group,actual_m=self.spec_actual_m)
        if self.paired_cutoff_events is not None:self.paired_cutoff_events[1].record()

    def execute(self,if_body,warm=False):
        h,x,m,n,c=self.head,self.x,self.m,self.n,self.cap
        dev=x.device;w=self.spec_wire_cap;k=h.sample_k
        screen_m=self.spec_actual_m
        if self.global_threshold:
            # A rank-local bypass must enter the collective but must not
            # screen stale hidden states. Preserve the real wire geometry.
            from .query_optimized import _effective_screen_rows
            _effective_screen_rows[(1,)](self.force,self.screen_actual_m,m,self.spec_actual_m,num_warps=1)
            screen_m=self.screen_actual_m
        s=h.candidates_dynamic(x,self.seed_cap,self.seed_count,max_k=self.seed_count,
            if_body=if_body,rowwise=True,seed_rows=self.seed_rows,
            # Native seed values are used by the qualified direct projection.
            seed_mode='native',prune_bounds=self.policy!='interval',actual_m=screen_m,
            head_events=self.paired_head_events,
            threshold_reduce=self.reduce_threshold if self.global_threshold else None)
        self.state=s
        inactive=torch.arange(m,device=dev)>=self.spec_actual_m
        if self.paired_route_events is not None:self.paired_route_events[0].record()
        s['bad'].bitwise_or_(inactive.to(s['bad'].dtype))
        row_bad=s['bad'].clone();self.bad=row_bad
        packet=torch.zeros((m,w+1),device=dev,dtype=torch.int64)
        self.y=packet
        def emit(keys,values,eligible,expected,cap):
            _pack_rows[(m,)](keys,values,eligible,expected,packet,self.force,
                n,self.spec_vocab_start,self.spec_vocab,k,cap,w,tr.next_power_of_2(cap),
                num_warps=4 if cap<=512 else 8)
        if self.direct:
            from lighthead.native.lt_backend.stochastic_direct import direct_pack as exact_pack
            from lighthead.native.lt_backend.direct_rescore import direct_pack_qualified
            dc=min(512,max(128,self.seed_count)) if self.policy=='interval' else max(128,self.seed_count)
            dc=max(w,min(c,dc))
            keys=torch.empty((m,dc),device=dev,dtype=torch.int32)
            raw=torch.empty((m,dc),device=dev,dtype=x.dtype)
            bad=torch.empty_like(row_bad);emitted=torch.empty_like(row_bad)
            fn=exact_pack if self.policy=='interval' else direct_pack_qualified
            if self.policy=='interval':
                topk=torch.full((m,),k,device=dev,dtype=torch.int32)
                fn(self,s,if_body,keys,raw,bad,dc,emitted_count=emitted,top_k=topk)
            else:fn(self,s,if_body,keys,raw,bad,dc,emitted_count=emitted)
            emit(keys,raw,bad==0,emitted,dc)
        if self.paired_route_events is not None:self.paired_route_events[1].record()
        # Exclude already certified rows from all cross-query union work.
        if self.packet_trace is not None:
            self.packet_trace[0].add_((packet[:,0]==1).sum())
        row_bad.bitwise_or_((packet[:,0]==1).to(row_bad.dtype))
        ids=torch.empty(c,device=dev,dtype=torch.int32)
        ct=torch.zeros(1,device=dev,dtype=torch.int32)
        ub=torch.zeros_like(ct)
        self.packed_count=ct
        mb=tr.next_power_of_2(m);tile=min(64,4096//mb) if m>16 else 256
        grid=(tr.cdiv(n,tile),)
        use_sparse=select_spec(self,s)
        def compact(rows,group):
            if use_sparse:
                sparse_union(s,ids,ct,ub,n,m,c,self.spec_actual_m,rows=rows,group=group)
            else:
                union_compact[grid](s['mask'],ids,ct,ub,n,m,mb,c,tile,rows,group,num_warps=4)
        def rescore(rows,group):
            z=h.native_linear(x,self.gather(ids,ct,c,ub))
            if self.policy=='interval':
                native_rows[(c,m)](x,h.w,h.wn,s['hn'],ids,ct,s['mask'],z,
                    row_bad,row_bad,row_bad,n,self.d,c,h.acc,tr.next_power_of_2(self.d),
                    False,True,True,rows,group,num_warps=4,enable_fp_fusion=False)
            keys=torch.empty((m,c),device=dev,dtype=torch.int32)
            val=torch.empty((m,c),device=dev,dtype=torch.float32)
            pack_union[(tr.cdiv(c,128),m)](ids,ct,z,s['mask'],keys,val,row_bad,n,c,c,128,
                ROW_BAD=True,Rows=rows,GROUP=group,num_warps=4)
            good=(rows==group)&(row_bad==0)&(ub[0]==0)&(ct[0]>0)&(ct[0]<=c)
            emit(keys,val,good,s['counts'],c)
        # Skip the vocabulary-wide union scan itself when all rows are direct.
        need=(row_bad==0).any()&~self.force
        if_body(need,lambda:compact(row_bad,0))
        flag=torch.empty(1,device=dev,dtype=torch.bool)
        groups=torch.empty(m,device=dev,dtype=torch.int32)
        recover=torch.empty(2,device=dev,dtype=torch.bool)
        _plan_rows[(1,)](ct,s['counts'],row_bad,ub,self.force,self.enabled,
            flag,groups,recover,m,mb,n,(c,),num_warps=1)
        if_body(flag[0],lambda:rescore(row_bad,0))
        for group in range(2):
            def retry(group=group):
                ct.zero_();ub.zero_()
                compact(groups,group)
                rescore(groups,group)
            if_body(recover[group],retry)
        if self.paired_route_events is not None:self.paired_route_events[2].record()
        # Native rescue by the smallest independently qualified bucket. A
        # failed row in one shard must not invalidate all the other rows.
        # Full-M local stock is exact for the qualified local shape and is
        # used only if no smaller bucket suffices or its packet remains bad.
        # Forced invalidation must still produce a sentinel for startup tests.
        if self.packet_trace is not None:
            self.packet_trace[1].add_((packet[:,0]==1).sum())
        if n>w:
            rows=torch.empty(m,device=dev,dtype=torch.int64)
            count=torch.empty((),device=dev,dtype=torch.int32)
            flags=torch.empty(len(self.rescue_sizes),device=dev,dtype=torch.bool)
            if self.rescue_sizes:
                _plan_dense_buckets[(1,)](packet,self.force,rows,count,flags,self.spec_actual_m,
                    self.packet_trace,self.rescue_state,m,w,self.rescue_sizes,mb,num_warps=1)
                for j,q in enumerate(self.rescue_sizes):
                    def dense(q=q,j=j):
                        z=self.stock(x.index_select(0,rows[:q]))[:,:n]
                        good=torch.isfinite(z).all(1)
                        vals,idx=z.topk(w+1,dim=1)
                        _finish_dense_packet[(q,)](idx,vals,good,rows,count,flags[j],packet,n,
                            self.spec_vocab_start,self.spec_vocab,k,w,w+1,tr.next_power_of_2(w+1),num_warps=4)
                    if_body(flags[j],dense)
            full=torch.empty((),device=dev,dtype=torch.bool)
            actual=torch.empty((),device=dev,dtype=torch.int32)
            original_rows=torch.arange(m,device=dev,dtype=torch.int64)
            _plan_full[(1,)](packet,self.force,self.spec_actual_m,full,actual,self.packet_trace,
                self.rescue_state,m,w,3+len(self.rescue_sizes),mb,num_warps=1)
            def full_dense():
                z=self.stock(x)[:,:n]
                good=torch.isfinite(z).all(1)
                vals,idx=z.topk(w+1,dim=1)
                _finish_dense_packet[(m,)](idx,vals,good,original_rows,actual,full,packet,n,
                    self.spec_vocab_start,self.spec_vocab,k,w,w+1,tr.next_power_of_2(w+1),num_warps=4)
            if_body(full,full_dense)
        if self.paired_route_events is not None:self.paired_route_events[3].record()
        if self.packet_trace is not None:
            self.packet_trace[-1].add_(((packet[:,0]!=1)&~inactive).sum())
        good=((packet[:,0]==1)|inactive).all()&~self.force
        self.route.copy_(good.to(torch.int32))
        self.used_capacity.zero_()
        self.stats[0].add_(1);self.stats[1].add_(good.to(torch.int64));self.stats[2].add_(ct.reshape(()).to(torch.int64))
        return packet
