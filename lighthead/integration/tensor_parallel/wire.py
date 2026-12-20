"""Fused metadata-only packet codec. No GEMM or approximate arithmetic here."""
import torch
import triton as tr
import triton.language as tl


def wire_dtype(dtype):
    if dtype==torch.float16:return tl.float16
    if dtype==torch.bfloat16:return tl.bfloat16
    raise ValueError('TP2 wire requires FP16 or BF16')

@tr.jit
def pack_wire(Keys,Values,Route,Out,N:tl.constexpr,C:tl.constexpr,RANK:tl.constexpr,B:tl.constexpr,DT:tl.constexpr=tl.float16):
    t=tl.program_id(1);j=tl.program_id(0)*B+tl.arange(0,B);good=tl.load(Route)==1
    active=(j>0)&(j<=C)&good
    key=tl.load(Keys+t*C+j-1,active,N).to(tl.int64)
    valid=active&(key>=0)&(key<N)
    v=tl.load(Values+t*C+j-1,valid,-float('inf')).to(DT,fp_downcast_rounding='rtne')
    raw=v.to(tl.int16,bitcast=True).to(tl.int64)&65535
    token=tl.where(valid,key+RANK*N,2*N)
    payload=(token<<16)|raw
    tl.store(Out+t*(C+1)+j,tl.where(j==0,good.to(tl.int64),payload),j<=C)

@tr.jit
def unpack_wire(Packet,Keys,Values,Bad,N:tl.constexpr,C:tl.constexpr,B:tl.constexpr,DT:tl.constexpr=tl.float16):
    t=tl.program_id(1);j=tl.program_id(0)*B+tl.arange(0,B);valid_j=j<2*C
    rank=j//C;slot=j%C
    status=tl.load(Packet+t*2*(C+1)+rank*(C+1),valid_j,0)
    p=tl.load(Packet+t*2*(C+1)+rank*(C+1)+slot+1,valid_j,0)
    key=p>>16;v=(p&65535).to(tl.int16).to(DT,bitcast=True).to(tl.float32)
    valid=(key>=rank*(N//2))&(key<(rank+1)*(N//2))&(tl.abs(v)<float('inf'))
    pad=(key==N)&(v==-float('inf'))
    if tl.sum((valid_j&((status!=1)|~(valid|pad))).to(tl.int32),0)>0:tl.atomic_or(Bad,1,sem='relaxed')
    tl.store(Keys+t*2*C+j,tl.where(valid,key,N).to(tl.int32),valid_j)
    tl.store(Values+t*2*C+j,tl.where(valid,v,-float('inf')),valid_j)

def encode_local(keys,values,route,n,rank,dtype=torch.float16):
    m,c=keys.shape
    out=torch.empty((m,c+1),device=keys.device,dtype=torch.int64)
    pack_wire[(tr.cdiv(c+1,128),m)](keys,values,route,out,n,c,rank,128,DT=wire_dtype(dtype),num_warps=4)
    return out

def decode_into(packet,keys,values,n,c,dtype=torch.float16):
    bad=torch.zeros(1,device=packet.device,dtype=torch.int32)
    unpack_wire[(tr.cdiv(2*c,128),packet.shape[0])](packet,keys,values,bad,n,c,128,DT=wire_dtype(dtype),num_warps=4)
    return bad[0]==0


@tr.jit
def pack_local_topk_wire(Keys, Values, Route, Out, N:tl.constexpr,
                         C:tl.constexpr, K:tl.constexpr, RANK:tl.constexpr,
                         B:tl.constexpr, W:tl.constexpr, SUPPORT:tl.constexpr,DT:tl.constexpr=tl.float16):
    # Single CTA per token; sort FP16 order keys and pack only final K entries.
    # Normalize signed zero ONLY in the comparison key, not in the payload.
    row=tl.program_id(0); j=tl.arange(0,B)
    route=tl.load(Route)==1
    active=(j<C)&route
    ids=tl.load(Keys+row*C+j,active,N)
    v=tl.load(Values+row*C+j,active,-float('inf')).to(DT,fp_downcast_rounding='rtne')
    f=v.to(tl.float32)
    valid=active&(ids>=0)&(ids<N)&(tl.abs(f)<float('inf'))
    pad=(ids==N)&(f==-float('inf'))
    raw=v.to(tl.int16,bitcast=True).to(tl.int32)&65535
    canonical=tl.where(f==0.,0,raw)
    ordered=tl.where((canonical&32768)!=0,canonical^65535,canonical^32768)
    # Lower bits encode a source slot. Invalid/padding slots sort last.
    order_key=tl.where(valid,(ordered.to(tl.int64)<<32)|j.to(tl.int64),-1)
    sorted_key=tl.sort(order_key,descending=True)
    good=route&(tl.sum(valid.to(tl.int32),0)>=K)&(tl.sum((active&~(valid|pad)).to(tl.int32),0)==0)
    kth=tl.sum(tl.where(j==K-1,sorted_key>>32,0),0)
    if SUPPORT:
        count=tl.sum((valid&(ordered>=kth)).to(tl.int32),0)
        good=good&(count>=K)&(count<=W)
    else:
        count=K
        if C>K:
            next_value=tl.sum(tl.where(j==K,sorted_key>>32,0),0)
            good=good&(kth>next_value)
    slot=(sorted_key&0xffffffff).to(tl.int32)
    send=(j<W)&(j<count)&good&(slot>=0)&(slot<C)
    token=tl.load(Keys+row*C+slot,send,0).to(tl.int64)+RANK*N
    result=tl.load(Values+row*C+slot,send,-float('inf')).to(DT,fp_downcast_rounding='rtne')
    bits=result.to(tl.int16,bitcast=True).to(tl.int64)&65535
    payload=(tl.where(send,token,2*N)<<16)|bits
    tl.store(Out+row*(W+1),good.to(tl.int64))
    tl.store(Out+row*(W+1)+1+j,payload,j<W)


def encode_local_topk(keys,values,route,n,rank,k,dtype=torch.float16):
    m,c=keys.shape
    if not 1<=k<=c:raise ValueError('local top-k packet capacity')
    out=torch.empty((m,k+1),device=keys.device,dtype=torch.int64)
    pack_local_topk_wire[(m,)](keys,values,route,out,n,c,k,rank,tr.next_power_of_2(c),k,False,DT=wire_dtype(dtype),num_warps=4)
    return out


def encode_local_support(keys,values,route,n,rank,k,width,dtype=torch.float16):
    m,c=keys.shape
    if not 1<=k<=width<=c:raise ValueError('local support packet capacity')
    out=torch.empty((m,width+1),device=keys.device,dtype=torch.int64)
    pack_local_topk_wire[(m,)](keys,values,route,out,n,c,k,rank,tr.next_power_of_2(c),width,True,DT=wire_dtype(dtype),num_warps=4)
    return out
