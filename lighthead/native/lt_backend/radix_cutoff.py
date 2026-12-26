"""Exact rowwise kth lower endpoint, without captured ATen Top-k.

Only the kth value is needed, not candidate indices or a full sorted list.
Perform MSB-first radix selection using integer histogram counts. Native
16-bit endpoints need two rounds, optional FP32 endpoints need four.
NaN in an endpoint row fails closed (returns NaN; existing validate_meta
rejects a nonfinite cutoff). Infinities keep their mathematical order.
"""
import torch
import triton as tr
import triton.language as tl


@tr.jit
def _hist(L,Prefix,Hist,Invalid,N:tl.constexpr,B:tl.constexpr,
          WIDTH:tl.constexpr,INF:tl.constexpr,SHIFT:tl.constexpr,MASK:tl.constexpr,FIRST:tl.constexpr):
    row=tl.program_id(1)
    i=tl.program_id(0)*B+tl.arange(0,B)
    x=tl.load(L+row.to(tl.int64)*N+i,i<N,0)
    if WIDTH==16:
        raw=x.to(tl.uint16,bitcast=True).to(tl.uint32)
        sign:tl.constexpr=0x8000
        allbits:tl.constexpr=0xffff
    else:
        raw=x.to(tl.uint32,bitcast=True)
        sign:tl.constexpr=0x80000000
        allbits:tl.constexpr=0xffffffff
    mag=raw&(sign-1)
    nan=mag>INF
    if FIRST:
        if tl.sum(((i<N)&nan).to(tl.int32),0)>0:
            tl.atomic_or(Invalid+row,1,sem='relaxed')
    raw=tl.where(mag==0,0,raw).to(tl.uint32)
    key=tl.where((raw&sign)!=0,raw^allbits,raw^sign).to(tl.uint32)
    prefix=tl.load(Prefix+row).to(tl.uint32)
    valid=(i<N)&~nan&((key&MASK)==prefix)
    digit=((key>>SHIFT)&255).to(tl.int32)
    counts=tl.histogram(digit,256,mask=valid)
    b=tl.arange(0,256)
    tl.atomic_add(Hist+row*256+b,counts,counts>0,sem='relaxed')


@tr.jit
def _pick(Prefix,Rank,Hist,Invalid,SHIFT:tl.constexpr):
    row=tl.program_id(0)
    b=tl.arange(0,256)
    c=tl.load(Hist+row*256+b)
    r=tl.load(Rank+row)
    above=tl.cumsum(c,axis=0,reverse=True)-c
    hit=(above<r)&(above+c>=r)
    digit=tl.max(tl.where(hit,b,-1),0)
    if digit>=0:
        prefix=tl.load(Prefix+row).to(tl.uint32)
        tl.store(Prefix+row,prefix|(digit.to(tl.uint32)<<SHIFT))
        tl.store(Rank+row,r-tl.sum(tl.where(b>digit,c,0),0))
    else:
        tl.store(Invalid+row,1)


@tr.jit
def _decode(Prefix,Invalid,Out,WIDTH:tl.constexpr,BF16:tl.constexpr):
    row=tl.program_id(0)
    key=tl.load(Prefix+row).to(tl.uint32)
    if WIDTH==16:
        raw=tl.where((key&0x8000)!=0,key^0x8000,key^0xffff)
        if BF16:
            v=(raw.to(tl.uint32)<<16).to(tl.float32,bitcast=True)
        else:
            v=raw.to(tl.uint16).to(tl.float16,bitcast=True).to(tl.float32)
    else:
        raw=tl.where((key&0x80000000)!=0,key^0x80000000,key^0xffffffff).to(tl.uint32)
        v=raw.to(tl.float32,bitcast=True)
    tl.store(Out+row,tl.where(tl.load(Invalid+row)!=0,float('nan'),v))


def radix_lower_cutoff(lower,k,max_k):
    if (lower.ndim!=2 or not lower.is_cuda or not lower.is_contiguous()
            or lower.dtype not in (torch.float16,torch.bfloat16,torch.float32)
            or k.shape!=(lower.shape[0],) or k.device!=lower.device
            or not 1<=max_k<=lower.shape[1] or lower.shape[1]>=2**31):
        raise ValueError('invalid radix kth-endpoint geometry')
    m,n=lower.shape
    width=32 if lower.dtype==torch.float32 else 16
    inf=0x7f800000 if width==32 else 0x7f80 if lower.dtype==torch.bfloat16 else 0x7c00
    prefix=torch.zeros((m,),device=lower.device,dtype=torch.int32)
    remaining=k.clamp(1,max_k).to(torch.int32).contiguous()
    invalid=torch.zeros_like(prefix)
    hist=torch.zeros((m,256),device=lower.device,dtype=torch.int32)
    b=2048
    for shift in range(width-8,-1,-8):
        first=shift==width-8
        mask=((1<<width)-1)^((1<<(shift+8))-1)
        if not first:hist.zero_()
        _hist[(tr.cdiv(n,b),m)](lower,prefix,hist,invalid,n,b,width,inf,shift,mask,first,num_warps=4)
        _pick[(m,)](prefix,remaining,hist,invalid,shift,num_warps=4)
    result=torch.empty((m,),device=lower.device,dtype=torch.float32)
    _decode[(m,)](prefix,invalid,result,width,lower.dtype==torch.bfloat16,num_warps=1)
    return result


def qualify_radix_cutoff(n,dtype,device):
    # Real vocabulary geometry, several dynamic k values and cutoff ties.
    # Eager ATen reference is outside any CUDA IF.
    i=torch.arange(n,device=device,dtype=torch.int64)
    a=((i*971+7)%4093-2046).to(torch.float32)/17
    rows=torch.stack((a,a.flip(0),(i%5-2).float(),-a)).to(dtype).contiguous()
    cap=min(2048,n)
    k=torch.tensor([1,min(65,cap),min(128,cap),cap],device=device,dtype=torch.int32)
    expected=rows.topk(cap,dim=1).values.gather(1,(k.long()-1)[:,None]).flatten().float()
    return torch.equal(radix_lower_cutoff(rows,k,cap),expected)
