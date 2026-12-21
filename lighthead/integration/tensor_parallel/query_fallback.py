"""Experimental TP2 query-local rescue, before the single compact AllGather.

Keep the qualified union GEMM when it fits. On overflow, rescore complete
terminal lists independently (FP32 accumulation -> FP16; relaxed rounding).
Only rows still unresolved enter a bucketed local dense GEMM. No collective
or CPU predicate inside any conditional branch.
"""
import torch
import torch.nn.functional as F
import triton as tr
import triton.language as tl
from lighthead.bounds.screening.kernels import union_compact
from .path import LocalPath
from .wire import wire_dtype


@tr.jit
def _emit(Packet, row, ids, vals, active, required, kind,
          N:tl.constexpr, W:tl.constexpr, RANK:tl.constexpr, B:tl.constexpr,DT:tl.constexpr=tl.float16):
    j=tl.arange(0,B)
    v=vals.to(DT)
    f=v.to(tl.float32)
    valid=active&(ids>=0)&(ids<N)&(tl.abs(f)<float('inf'))
    pad=active&(ids==N)&(f==-float('inf'))
    raw=v.to(tl.int16,bitcast=True).to(tl.int32)&65535
    canonical=tl.where(f==0.,0,raw)
    ordered=tl.where((canonical&32768)!=0,canonical^65535,canonical^32768)
    # Value first, then smaller original ID. Unlike strict mode, cutoff ties
    # may be broken after the entire candidate set has been rescored.
    order=tl.sort(tl.where(valid,(ordered.to(tl.int64)<<32)|(N-ids).to(tl.int64),-1),descending=True)
    count=tl.sum(valid.to(tl.int32),0)
    good=(required>=1)&(required<=W)&(count>=required)&(tl.sum((active&~(valid|pad)).to(tl.int32),0)==0)
    if good:
        sent=(j<W)&(order>=0)
        key=N-(order&0xffffffff)+RANK*N
        code=(order>>32).to(tl.int32)
        bits=tl.where((code&32768)!=0,code^32768,code^65535)&65535
        payload=(tl.where(sent,key,2*N)<<16)|tl.where(sent,bits,65408 if DT==tl.bfloat16 else 64512).to(tl.int64)
        tl.store(Packet+row*(W+1),kind)
        tl.store(Packet+row*(W+1)+1+j,payload,j<W)


@tr.jit
def _union_packet(Ids, Count, Logits, Mask, RowBad, UnionBad, K, Packet,
                  N:tl.constexpr,C:tl.constexpr,W:tl.constexpr,RANK:tl.constexpr,B:tl.constexpr,DT:tl.constexpr=tl.float16):
    r=tl.program_id(0)
    ct=tl.load(Count)
    if (tl.load(RowBad+r)==0)&(tl.load(UnionBad)==0)&(ct>0)&(ct<=C):
        j=tl.arange(0,B);active=(j<C)&(j<ct)
        ids=tl.load(Ids+j,active,N)
        valid=active&(ids>=0)&(ids<N)
        keep=valid&tl.load(Mask+r*N+ids,valid,False)
        # Invalid union IDs are not padding: reject this row.
        keys=tl.where(keep,ids,tl.where(active&~valid,-1,N))
        v=tl.load(Logits+r*C+j,keep,-float('inf'))
        _emit(Packet,r,keys,v,j<C,tl.load(K+r),1,N,W,RANK,B,DT)


@tr.jit
def _terminal_rescore(X, Weight, Seed, SeedValues, Terminal, Count, RowBad,
                      Mask, Packet, Keys, Values, N:tl.constexpr,D:tl.constexpr,
                      S:tl.constexpr,C:tl.constexpr,W:tl.constexpr,
                      BD:tl.constexpr,CTA:tl.constexpr):
    r=tl.program_id(1);p=tl.program_id(0)
    count=tl.load(Count+r)
    if (tl.load(Packet+r*(W+1))==0)&(tl.load(RowBad+r)==0)&(count>=0)&(count+S<=C):
        j=tl.arange(0,BD)
        x=tl.load(X+r*D+j,j<D,0).to(tl.float32)
        for slot in range(p,count+S,CTA):
            if slot<S:
                key=tl.load(Seed+r*S+slot).to(tl.int32)
                z=tl.load(SeedValues+r*S+slot)
            else:
                key=tl.load(Terminal+r*N+slot-S)
                w=tl.load(Weight+key.to(tl.int64)*D+j,(j<D)&(key>=0)&(key<N),0).to(tl.float32)
                z=tl.sum(x*w,0)
            keep=(key>=0)&(key<N)&tl.load(Mask+r*N+key,(key>=0)&(key<N),False)
            tl.store(Keys+r*C+slot,tl.where(keep,key,-1))
            tl.store(Values+r*C+slot,z)


@tr.jit
def _terminal_packet(Keys, Values, Count, RowBad, K, Packet,
                     N:tl.constexpr,S:tl.constexpr,C:tl.constexpr,W:tl.constexpr,
                     RANK:tl.constexpr,B:tl.constexpr,DT:tl.constexpr=tl.float16):
    r=tl.program_id(0);count=tl.load(Count+r)
    if (tl.load(Packet+r*(W+1))==0)&(tl.load(RowBad+r)==0)&(count>=0)&(count+S<=C):
        j=tl.arange(0,B);active=(j<C)&(j<count+S)
        ids=tl.load(Keys+r*C+j,active,N)
        vals=tl.load(Values+r*C+j,active,-float('inf'))
        _emit(Packet,r,ids,vals,active,tl.load(K+r),2,N,W,RANK,B,DT)


@tr.jit
def _dense_packet(Indices, Logits, Valid, Rows, Count, K, Packet,
                  N:tl.constexpr,W:tl.constexpr,RANK:tl.constexpr,B:tl.constexpr,DT:tl.constexpr=tl.float16):
    slot=tl.program_id(0)
    if (slot<tl.load(Count))&tl.load(Valid+slot):
        r=tl.load(Rows+slot)
        j=tl.arange(0,B)
        ids=tl.load(Indices+slot*W+j,j<W,N).to(tl.int32)
        vals=tl.load(Logits+slot*W+j,j<W,-float('inf'))
        _emit(Packet,r,ids,vals,j<W,tl.load(K+r),3,N,W,RANK,B,DT)


@tr.jit
def _plan_primary(Count, Bad, Force, Flag, C:tl.constexpr):
    count=tl.load(Count)
    tl.store(Flag,(count>0)&(count<=C)&(tl.load(Bad)==0)&~tl.load(Force))


@tr.jit
def _plan_sparse(Packet, RowBad, Counts, Force, Flag,
                 M:tl.constexpr,W:tl.constexpr,C:tl.constexpr,B:tl.constexpr):
    r=tl.arange(0,B)
    status=tl.load(Packet+r*(W+1),r<M,1)
    bad=tl.load(RowBad+r,r<M,1)
    count=tl.load(Counts+r,r<M,C+1)
    any_retry=tl.sum(((r<M)&(status==0)&(bad==0)&(count<=C)).to(tl.int32),0)>0
    tl.store(Flag,any_retry&~tl.load(Force))


@tr.jit
def _plan_dense(Packet, Force, Rows, Count, Flags,
                M:tl.constexpr,W:tl.constexpr,B:tl.constexpr,BUCKETS:tl.constexpr):
    r=tl.arange(0,B)
    missing=(r<M)&(tl.load(Packet+r*(W+1),r<M,1)==0)
    count=tl.sum(missing.to(tl.int32),0)
    # A permutation of real row IDs, missing rows first. No dynamic shape,
    # host count read, or argsort for each captured branch.
    order=tl.sort(tl.where(r<M,tl.where(missing,r,r+B),2*B),descending=False)
    tl.store(Rows+r,order%B,r<M)
    tl.store(Count,count)
    previous=0
    for i in tl.static_range(len(BUCKETS)):
        b=BUCKETS[i]
        tl.store(Flags+i,(count>previous)&(count<=b)&~tl.load(Force))
        previous=b


def buckets(m):
    """Smallest power-of-two bucket, with exact M as the final bucket."""
    return sorted({min(m,1<<i) for i in range((m-1).bit_length()+1)})


class QueryFallbackPath(LocalPath):
    def __init__(self,head,x,native,cap,seed_count,stock,*,rank,dynamic,profile=False):
        # Width is independent of the union capacity. Dynamic requests with
        # K>seed_count bypass this experimental route at the serving guard.
        super().__init__(head,x,native,cap,seed_count,stock,rank=rank,
                         packet_width=seed_count,graph=False,dynamic=dynamic)
        self.fixed_k=torch.full((self.m,),head.sample_k,device=x.device,dtype=torch.int32)
        self.rescue_cap=min(self.n,max(512,seed_count))
        self.row_fallback=True
        self.query_events=[torch.cuda.Event(enable_timing=True,external=True) for _ in range(4)] if profile else None

    def execute(self,if_body,warm=False):
        h,x,m,n,c=self.head,self.x,self.m,self.n,self.cap
        w=self.packet_cap;dev=x.device
        k=self.runtime_k if self.dynamic else self.fixed_k
        s=h.candidates_dynamic(x,self.seed_cap,self.seed_count,rowwise=True,
                               runtime_k=k if self.dynamic else None,
                               max_k=self.seed_count,if_body=if_body)
        self.state=s
        row_bad=s['bad'];self.bad=row_bad
        packet=torch.zeros((m,w+1),device=dev,dtype=torch.int64)
        ids=torch.empty(c,device=dev,dtype=torch.int32)
        ct=torch.zeros(1,device=dev,dtype=torch.int32)
        ub=torch.zeros_like(ct)
        self.packed_count=ct
        mb=tr.next_power_of_2(m);vb=min(64,4096//mb) if m>16 else 256
        union_compact[(tr.cdiv(n,vb),)](s['mask'],ids,ct,ub,n,m,mb,c,vb,row_bad,0,num_warps=4)
        def primary():
            z=h.native_linear(x,self.gather(ids,ct,c,ub))
            _union_packet[(m,)](ids,ct,z,s['mask'],row_bad,ub,k,packet,n,c,w,self.rank,tr.next_power_of_2(c),DT=wire_dtype(x.dtype),num_warps=4)
        if self.query_events:self.query_events[0].record()
        primary_flag=torch.empty((),device=dev,dtype=torch.bool)
        _plan_primary[(1,)](ct,ub,self.force,primary_flag,c,num_warps=1)
        if_body(primary_flag,primary)

        if self.query_events:self.query_events[1].record()
        # Reuse the validated per-query terminal list: no second full-vocab
        # scan and no candidate cutoff before FP16 scoring.
        rc=self.rescue_cap
        def sparse_rescue():
            keys=torch.empty((m,rc),device=dev,dtype=torch.int32)
            values=torch.empty((m,rc),device=dev,dtype=torch.float32)
            _terminal_rescore[(min(128,rc),m)](
                x,h.w,s['seed'],s['seed_values'],s['terminal_ids'],s['terminal'],
                row_bad,s['mask'],packet,keys,values,n,self.d,self.seed_count,rc,w,
                tr.next_power_of_2(self.d),min(128,rc),num_warps=4,enable_fp_fusion=False)
            _terminal_packet[(m,)](keys,values,s['terminal'],row_bad,k,packet,n,self.seed_count,rc,w,self.rank,tr.next_power_of_2(rc),DT=wire_dtype(x.dtype),num_warps=4)
        retry_flag=torch.empty((),device=dev,dtype=torch.bool)
        _plan_sparse[(1,)](packet,row_bad,s['counts'],self.force,retry_flag,m,w,rc,mb,num_warps=1)
        if_body(retry_flag,sparse_rescue)

        if self.query_events:self.query_events[2].record()
        # Pack ONLY the still unresolved rows, pad to the smallest captured
        # bucket, and apply the original FP16 shard weights. Full M is used
        # only when the number of failed queries itself requires that bucket.
        bs=buckets(m)
        count=torch.empty(1,device=dev,dtype=torch.int32)
        ids_dense=torch.empty(m,device=dev,dtype=torch.int64)
        flags=torch.empty(len(bs),device=dev,dtype=torch.bool)
        _plan_dense[(1,)](packet,self.force,ids_dense,count,flags,m,w,mb,tuple(bs),num_warps=1)
        for i,b in enumerate(bs):
            def dense(b=b):
                rows=ids_dense[:b]
                z=F.linear(x.index_select(0,rows),h.w)
                valid=torch.isfinite(z).all(dim=1)
                vals,idx=z.topk(w,dim=1)
                _dense_packet[(b,)](idx,vals,valid,rows,count,k,packet,n,w,self.rank,tr.next_power_of_2(w),DT=wire_dtype(x.dtype),num_warps=4)
            if_body(flags[i],dense)
        if self.query_events:self.query_events[3].record()
        # Explicit force/bypass must never publish a valid status, including
        # unconditional startup warm-up execution of conditional bodies.
        packet.masked_fill_(self.force,0)
        self.route.copy_(((packet[:,0]>0)&(packet[:,0]<3)).all().to(torch.int32))
        self.stats[0].add_(1);self.stats[1].add_(self.route.to(torch.int64));self.stats[2].add_(ct[0].to(torch.int64))
        self.y=packet
        return packet
