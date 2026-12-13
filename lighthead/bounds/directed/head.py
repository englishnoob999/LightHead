"""New independently built metadata. No joint quantization empirical bound arrays reused."""
import torch
import triton as tr
from . import kernels as k
from .mathbound import acc_bound
from lighthead.quantization.objectives.quant import Objective,fit_base,fit_residual,reconstruct
from lighthead.kernels.native_layers.core import unpack
from lighthead.core.segmented.spec import PLANES

def upper_f32(x):
    # For nonnegative, exact binary64 dyadic envelope values only.
    y=x.float();return torch.where(y.double()<x,torch.nextafter(y,torch.full_like(y,float('inf'))),y).contiguous()

def norm(x):
    x=x.contiguous();d=x.shape[-1];out=torch.empty(x.shape[:-1],device=x.device,dtype=torch.float32)
    k.norm_rows[(out.numel(),)](x,out,d,tr.next_power_of_2(d),num_warps=4,enable_fp_fusion=False)
    return out

class StrictHead:
    def __init__(self,w,asset,variant,group=256,grid=9,iters=3,ctas=512,base_mode="humming"):
        from humming.layer import HummingLayer
        from humming import ops
        from humming.utils.weight import dequantize_weight
        from lighthead.core.variant.spec import parse_variant
        from lighthead.data.channel_layout.plan import layout
        bits,method,_,tile,policy,_,objective,signed,_,qg,order,plane_obj,joint,jp,rescue=parse_variant(variant)
        self.w=w.contiguous();self.n,self.d=w.shape;self.g=qg;self.bg=group;self.ng=self.d//group;self.ctas=ctas;self.acc=acc_bound(self.d)
        if w.dtype!=torch.float16 or not bool(torch.isfinite(w).all()) or self.d%qg or self.d%group or self.d%128 or self.d>65536 or self.n>2**30 or bits not in (4,5,6,7) or joint!='none' or rescue or method not in PLANES or tile!=1:
            raise ValueError('strict supports finite FP16, aligned unbiased single branch, 4..7 bits, no joint/rescue/tile override')
        configs=PLANES[method]
        if not configs or len(configs)>3 or any(b not in (1,2) for b in configs):raise ValueError('unsupported residual format')
        l=layout(asset,'original',order,'norm',0,bits,6,qg,128,'l2',w.device)
        if not torch.equal(l.diag,torch.ones_like(l.diag)):raise ValueError('non-identity transform unsupported')
        self.perm=l.perm;proxy=asset['stats']['original']['norm'].to(w.device).double()[self.perm]
        sigma=asset['stats']['original'].get('residual');sigma=None if sigma is None else sigma.to(w.device).double()[self.perm].abs()
        obj=Objective(proxy,qg,objective,sigma);robj=None if plane_obj=='legacy' else Objective(proxy,qg,plane_obj)
        self.layer=HummingLayer(shape_n=self.n,shape_k=self.d,weight_config={'dtype':f'int{bits}','group_size':qg},torch_dtype=torch.float16).to(w.device)
        sc=self.layer.weight_schema
        if sc.b_dtype.num_bits!=bits or getattr(sc,'has_zero_point',False) or (getattr(sc,'hadamard_block_size',0) or 0)>1:raise ValueError('unsupported Humming schema')
        self.base_mode=base_mode;self.direct_q=torch.empty((self.n,self.d),device=w.device,dtype=torch.float32) if base_mode=="directed" else None
        wn=[];qn=[];r0=[];parts=[[] for _ in configs]
        for st in range(0,self.n,512):
            ww=w[st:st+512].index_select(1,self.perm).double();q,s,c=fit_base(ww,bits,qg,obj,signed,grid,iters)
            raw=ops.pack_weight((c+(1<<(bits-1))).contiguous(),bits)
            try:decoded=ops.unpack_weight(raw,bits,dtype=torch.int32)
            except TypeError:decoded=ops.unpack_weight(raw,bits)
            if not torch.equal(decoded.int(),c+(1<<(bits-1))):raise ValueError('pack/unpack mismatch')
            q=reconstruct(decoded.int()-(1<<(bits-1)),s,qg);qh=q.half().double()
            if s.dtype!=torch.float16 or not bool(torch.isfinite(qh).all()):raise ValueError('nonfinite FP16 dequant')
            # Check every chunk, not only the first. This checks the software decoder,
            # NOT the transformed hardware GEMM's undocumented execution.
            dq=dequantize_weight(raw,s,None,None,sc.b_dtype,packed=True).double()
            if not bool(((dq==q)|(dq==qh)).all()):raise ValueError('software dequant outside declared model')
            self.layer.weight[st:st+len(ww)].copy_(raw);self.layer.weight_scale[st:st+len(ww)].copy_(s)
            # All differences/sums of these half-scale integer codes are exactly
            # representable in binary64 (bounded integer multiple of 2^-24).
            if self.direct_q is not None:self.direct_q[st:st+len(ww)].copy_(q.float())
            r=ww-q;rh=ww-qh
            wn.append(norm(ww.float()));qn.append(norm(upper_f32(torch.maximum(q.abs(),qh.abs()))))
            def envelope():return norm(upper_f32(torch.maximum(r.abs(),rh.abs())).reshape(-1,self.ng,group))
            r0.append(envelope())
            for j,b in enumerate(configs):
                p,ss,_=fit_residual(r,qg,b,proxy,robj,grid,iters)
                if ss.dtype!=torch.float16 or not bool(torch.isfinite(ss).all()):raise ValueError('bad residual scale')
                v=reconstruct(2*unpack(p,b)-((1<<b)-1),ss,qg)
                r=r-v;rh=rh-v;parts[j].append((p,ss,envelope()))
            if st==0 or st//512%16==0 or st+len(ww)==self.n:print('[directed bounds] strict metadata',st+len(ww),'/',self.n,flush=True)
        self.wn=torch.cat(wn);self.qn=torch.cat(qn);self.r0=torch.cat(r0)
        self.planes=[(*[torch.cat([p[i] for p in z]) for i in range(3)],b) for z,b in zip(parts,configs)]
        if not all(bool(torch.isfinite(z).all()) for z in (self.wn,self.qn,self.r0,*[p[2] for p in self.planes])):raise ValueError('nonfinite metadata')
        self.additional_mib=sum(z.numel()*z.element_size() for z in (self.layer.weight,self.layer.weight_scale,self.wn,self.qn,self.r0,*[z for p in self.planes for z in p[:3]]))/2**20
        if self.direct_q is not None:self.additional_mib+=self.direct_q.numel()*4/2**20
        self.layer.transform()
        self.sample_k=20

    def candidates(self,x,seed_capacity,seed_count,snapshots=False):
        m,d=x.shape;n=self.n;dev=x.device
        hp=x.index_select(1,self.perm).contiguous();y=self.layer(hp)
        if y.ndim!=2 or y.shape[0]!=m or y.shape[1]<n or y.dtype!=torch.float16:raise ValueError('unexpected Humming output')
        y=y[:,:n].contiguous();hn=norm(x);an=norm(hp.reshape(m,self.ng,self.bg));bad=torch.zeros(1,device=dev,dtype=torch.int32)
        seed=y.topk(seed_count,dim=1).indices.contiguous();sl=torch.empty((m,seed_count),device=dev,dtype=torch.float32);su=torch.empty_like(sl)
        k.native_rows[(seed_count,m)](x,self.w,self.wn,hn,seed,bad,bad,bad,sl,su,bad,n,d,seed_count,self.acc,tr.next_power_of_2(d),True,False,num_warps=4,enable_fp_fusion=False)
        t=sl.topk(self.sample_k,dim=1).values[:,-1].contiguous();sm=torch.zeros((m,n),device=dev,dtype=torch.bool);sm.scatter_(1,seed,True)
        zl=torch.empty((m,n),device=dev,dtype=torch.float32);zh=torch.empty_like(zl);lo=torch.empty_like(zl);hi=torch.empty_like(zl)
        if self.direct_q is not None:k.coarse_direct[(n,m)](hp,self.direct_q,zl,zh,n,d,tr.next_power_of_2(d),num_warps=4,enable_fp_fusion=False)
        k.initial[(tr.cdiv(n,64),m)](y,self.qn,self.wn,self.r0,an,hn,zl,zh,lo,hi,bad,n,self.ng,tr.next_power_of_2(self.ng),self.acc,64,self.direct_q is not None,num_warps=4,enable_fp_fusion=False)
        src=torch.empty((m,n),device=dev,dtype=torch.int32);ct=torch.zeros(m,device=dev,dtype=torch.int32)
        def compact():
            ct.zero_();k.compact[(tr.cdiv(n,256),m)](hi,sm,t,src,ct,bad,n,256,num_warps=4)
        compact();initial=ct.clone();stages=[]
        if snapshots:stages.append((lo.clone(),hi.clone(),ct.clone()))
        for p,s,r,b in self.planes:
            k.refine[(self.ctas,m)](hp,an,hn,src,ct,p,s,r,self.wn,zl,zh,lo,hi,t,bad,n,d,self.g,self.ng,b,self.acc,tr.next_power_of_2(d),tr.next_power_of_2(self.ng),self.ctas,num_warps=4,enable_fp_fusion=False)
            compact()
            if snapshots:stages.append((lo.clone(),hi.clone(),ct.clone()))
        mask=(hi>=t[:,None])|sm
        # Distinct seed ids guaranteed by topk indices; runtime consistency
        # check covers count and full mask, not just the compact list prefix.
        ok=(bad[0]==0)&torch.isfinite(x).all()&torch.isfinite(t).all()&torch.isfinite(sl).all()&torch.isfinite(su).all()&(ct>=0).all()&(ct<=initial).all()&(mask.sum(1)==ct+seed_count).all()
        return dict(mask=mask,lower=lo,upper=hi,seed=seed,seed_mask=sm,seed_lower=sl,seed_upper=su,threshold=t,initial=initial,terminal=ct,terminal_lists=list(src.unbind(0)),ok=ok,hn=hn,stages=stages,bad=bad)
