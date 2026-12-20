"""Experimental uniform 8-bit, centered-digit split for the Native head.

The encoded signed integer c has eight bits; W8=(c-offset)*step.
Arithmetic high digit: c >> low_bits. Unsigned low digit: c & mask.
Centering the low digit avoids a systematic truncation error in screening.
Both digits are computed from ONE quantization, never separately fitted.
"""
import torch
import torch.nn.functional as F
from lighthead.bounds.directed.head import norm, upper_f32
from lighthead.bounds.directed.mathbound import acc_bound
from lighthead.bounds.geometry.core import Geometry, variable_groups
from lighthead.quantization.ablation import certificate_diagonal

def pack_low(codes, bits):
    if not 1 <= bits <= 5 or codes.ndim != 2 or codes.shape[1] % 8:
        raise ValueError('invalid packed low digit geometry')
    n,d=codes.shape
    shifts=torch.arange(8,device=codes.device,dtype=torch.int64)*bits
    word=(codes.reshape(n,d//8,8).to(torch.int64)<<shifts).sum(-1)
    byte_shifts=torch.arange(bits,device=codes.device,dtype=torch.int64)*8
    return ((word[...,None]>>byte_shifts)&255).to(torch.uint8).reshape(n,d*bits//8).contiguous()

def unpack_low(packed,bits):
    n,nb=packed.shape
    if not 1 <= bits <= 5 or nb%bits:
        raise ValueError('invalid packed low digit geometry')
    byte_shifts=torch.arange(bits,device=packed.device,dtype=torch.int64)*8
    word=(packed.reshape(n,-1,bits).to(torch.int64)<<byte_shifts).sum(-1)
    shifts=torch.arange(8,device=packed.device,dtype=torch.int64)*bits
    return ((word[...,None]>>shifts)&((1<<bits)-1)).to(torch.int32).reshape(n,-1)

def quantize_split(w,group,high_bits):
    """Return signed high digit, unsigned low digit, stored native scale.

    BF16 is currently restricted to direct INT8 (no low-digit arithmetic).
    """
    if not 3<=high_bits<=8 or w.ndim!=2 or w.shape[1]%group:
        raise ValueError('invalid split geometry')
    if w.dtype==torch.bfloat16 and high_bits!=8:
        raise ValueError('BF16 supports direct INT8 only')
    low_bits=8-high_bits
    factor=1<<low_bits
    offset=factor//2
    x=w.double().reshape(len(w),-1,group)
    # Symmetric coverage around zero in the shifted signed-code lattice.
    # The high scale is the one Humming actually stores. The low step is
    # derived exactly from it in FP32/FP64, not separately rounded to half.
    dtype=torch.bfloat16 if w.dtype==torch.bfloat16 else torch.float16
    minimum=2**-45 if dtype==torch.bfloat16 else 2**-24
    scale=(x.abs().amax(-1)*(factor/(127-offset))).to(dtype).clamp_min(minimum)
    step=scale.double()[...,None]/factor
    code=(torch.round(x/step)+offset).clamp(-128,127).to(torch.int32)
    high=code>>low_bits
    low=code&(factor-1)
    return high.reshape_as(w).contiguous(),low.reshape_as(w).contiguous(),scale.contiguous()

def initialize_split(head,w,asset,high_bits,group,ctas,warps,seed_backend,*,memory_guard=None):
    def memory(label=None,*,force=False,report=False):
        if memory_guard is not None:memory_guard.checkpoint(label,force=force,report=report)
    memory('split INT8 validation',report=True)
    from humming.layer import HummingLayer
    from humming import ops
    from humming.utils.weight import dequantize_weight
    if w.dtype not in (torch.float16,torch.bfloat16) or not bool(torch.isfinite(w).all()):
        raise ValueError('INT8 requires finite native 16-bit weights')
    bf16=w.dtype==torch.bfloat16
    if bf16:
        from lighthead.bounds.bf16 import weight_domain_ok,residual_envelope
        if high_bits!=8 or not weight_domain_ok(w):
            raise ValueError('BF16 supports direct INT8 within the experimental arithmetic domain')
    n,d=w.shape
    qg=128
    if d%qg or n%128 or not 3<=high_bits<=8:
        raise ValueError('split INT8 requires aligned geometry and high bits 3..8')
    dev=w.device;lb=8-high_bits;factor=1<<lb
    head.w=w.contiguous();head.n=n;head.d=d;head.g=qg
    head.perm=torch.arange(d,device=dev,dtype=torch.long)
    head.acc=acc_bound(d);head.ctas=ctas;head.warps=warps
    head.seed_backend=seed_backend;head.pipeline='split_int8'
    head.base_mode='humming';head.direct_q=None;head.bias=None
    head.sample_k=20;head.split_bits=(high_bits,lb)
    layer=HummingLayer(shape_n=n,shape_k=d,weight_config={'dtype':f'int{high_bits}','group_size':qg},torch_dtype=w.dtype).to(dev)
    schema=layer.weight_schema
    if (schema.b_dtype.num_bits!=high_bits or getattr(schema,'has_zero_point',False)
            or (getattr(schema,'hadamard_block_size',0) or 0)>1):
        raise ValueError('unsupported split INT8 Humming schema')
    head.layers=[layer]
    batch=512
    # Keep one packed low bitstream and one untransformed scale copy.
    packed_parts=[];scale_parts=[];norm_parts=[];weight_norm_parts=[]
    residual_sum=torch.zeros(d,device=dev,dtype=torch.float64)
    def decoded(raw,scale):
        try:c=ops.unpack_weight(raw,high_bits,dtype=torch.int32)
        except TypeError:c=ops.unpack_weight(raw,high_bits)
        return (c.int()-(1<<(high_bits-1))).double()*scale.double().repeat_interleave(qg,dim=1)
    for st in range(0,n,batch):
        memory(f'split INT8 fit {st}/{n}',report=st%8192==0)
        ww=head.w[st:st+batch]
        hi,lo,sc=quantize_split(ww,qg,high_bits)
        raw=ops.pack_weight((hi+(1<<(high_bits-1))).contiguous(),high_bits)
        q=decoded(raw,sc)
        expected=hi.double()*sc.double().repeat_interleave(qg,dim=1)
        if not torch.equal(q,expected):
            raise ValueError('split high pack/unpack mismatch')
        dq=dequantize_weight(raw,sc,None,None,schema.b_dtype,packed=True).double()
        qh=q.to(w.dtype).double()
        if bf16 and bool((torch.maximum(q.abs(),qh.abs())>1024).any()):
            raise ValueError('BF16 decoded INT8 base outside arithmetic domain')
        if sc.dtype!=w.dtype or layer.weight_scale.dtype!=w.dtype or not bool(torch.isfinite(sc).all()):
            raise ValueError('invalid INT8 scale dtype')
        if not bool(torch.isfinite(qh).all()) or not bool(((dq==q)|(dq==qh)).all()):
            raise ValueError('split high dequant mismatch')
        layer.weight[st:st+len(ww)].copy_(raw)
        layer.weight_scale[st:st+len(ww)].copy_(sc)
        if lb:
            pl=pack_low(lo,lb)
            if not torch.equal(unpack_low(pl,lb),lo):
                raise ValueError('split low pack/unpack mismatch')
            packed_parts.append(pl)
        scale_parts.append(sc)
        weight_norm_parts.append(norm(ww.float()))
        norm_parts.append(norm(upper_f32(torch.maximum(q.abs(),qh.abs()))))
        r0=torch.maximum((ww.double()-q).abs(),(ww.double()-qh).abs())
        residual_sum+=r0.square().sum(0)
    memory('split INT8 base concatenate',force=True,report=True)
    head.wn=torch.cat(weight_norm_parts);head.qn=torch.cat(norm_parts);head.qns=[head.qn]
    packed=torch.cat(packed_parts) if lb else None;scales=torch.cat(scale_parts)
    # Same weighted channel partition / power-of-two diagonal as progressive metadata.
    ngamma=asset['stats']['original']['norm'].to(dev).double()
    order=ngamma.abs().argsort(descending=True,stable=True)
    diag=certificate_diagonal(ngamma,(residual_sum/n).sqrt(),True)
    hot=min(128,max(0,((d+group-1)//group-1)*16))
    groups=variable_groups(order,group,hot,16) if hot else list(order.split(group))
    head.geom=Geometry('native',groups,diag,'global')
    head.ng=len(groups);head.db32=diag.float();head.inv_diag=(1/head.db32).contiguous()
    head.group_width=max(map(len,groups))
    head.group_ids=torch.stack([F.pad(z,(0,head.group_width-len(z)),value=d) for z in groups]).contiguous()
    def group_norm(z):
        return torch.stack([norm(upper_f32((z[:,ix]*diag[ix]).abs())) for ix in groups],dim=1).contiguous()
    r0_parts=[];r1_parts=[];corr_norm=[]
    for st in range(0,n,batch):
        memory(f'split INT8 residual {st}/{n}',report=st%8192==0)
        ww=head.w[st:st+batch].double()
        sc=scales[st:st+len(ww)]
        q=decoded(layer.weight[st:st+len(ww)].contiguous(),sc)
        qh=q.to(w.dtype).double()
        r=ww-q;rh=ww-qh
        mag=torch.maximum(r.abs(),rh.abs())
        # Bound BOTH actual possible dequantization roundings. BF16 dyadic
        # subtraction can round in FP64; use the same outward envelope as
        # the existing progressive BF16 path.
        if bf16:mag=residual_envelope(mag,1)
        r0_parts.append(group_norm(mag))
        if lb:
            low=unpack_low(packed[st:st+len(ww)],lb)
            correction=(low.double()-factor//2)*sc.double().repeat_interleave(qg,dim=1)/factor
            r1_parts.append(group_norm(torch.maximum((r-correction).abs(),(rh-correction).abs())))
            corr_norm.append(norm(upper_f32(correction.abs())))
    memory('split INT8 residual concatenate',force=True,report=True)
    head.r0=torch.cat(r0_parts)
    head.planes=[];extra_meta=[]
    if lb:
        r1=torch.cat(r1_parts);cn=torch.cat(corr_norm)
        head.planes=[(packed,scales,r1,cn,lb,1.)];extra_meta=[r1,cn]
    if not all(bool(torch.isfinite(z).all()) for z in (head.wn,head.qn,head.r0,head.db32,head.inv_diag,scales,*extra_meta)):
        raise ValueError('invalid split INT8 metadata')
    memory('split INT8 Humming transform',force=True,report=True)
    layer.transform()
    size=lambda z:z.numel()*z.element_size()
    head.weight_bytes=size(layer.weight)+size(layer.weight_scale)
    head.meta_bytes=sum(map(size,(head.wn,head.qn,head.r0,head.db32,head.inv_diag,head.group_ids)))
    head.plane_bytes=[sum(map(size,(packed,scales,r1,cn)))] if lb else []
    head.additional_mib=(head.weight_bytes+head.meta_bytes+sum(head.plane_bytes))/2**20
    label=f'split INT8 {high_bits}+{lb}, one refinement' if lb else 'direct INT8, no refinement'
    print(f'[LightHead] Experimental {label}, auxiliary {head.additional_mib:.1f} MiB',flush=True)
