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
