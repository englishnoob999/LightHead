"""Shared kernels for query-local packet construction and rescue."""
import triton as tr
import triton.language as tl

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
def _plan_sparse(Packet, RowBad, Counts, Force, Flag,
                 M:tl.constexpr,W:tl.constexpr,C:tl.constexpr,B:tl.constexpr,ActualM=None):
    r=tl.arange(0,B)
    status=tl.load(Packet+r*(W+1),r<M,1)
    bad=tl.load(RowBad+r,r<M,1)
    count=tl.load(Counts+r,r<M,C+1)
    real=M if ActualM is None else tl.load(ActualM)
    any_retry=tl.sum(((r<real)&(status==0)&(bad==0)&(count<=C)).to(tl.int32),0)>0
    tl.store(Flag,any_retry&~tl.load(Force))

def buckets(m):
    """Smallest power-of-two bucket, with exact M as the final bucket."""
    return sorted({min(m,1<<i) for i in range((m-1).bit_length()+1)})
