"""joint quantization quantization and variable geometry, with independently outward-rounded metadata."""
from lighthead.bounds.directed.head import norm,upper_f32
from lighthead.bounds.directed.mathbound import acc_bound
import torch
import torch.nn.functional as F
from lighthead.data.channel_layout.plan import weight_branch
from lighthead.data.geometry_io.bounds import gamma
from lighthead.bounds.geometry.core import Geometry,variable_groups,normal_diag,safe
from lighthead.kernels.native_layers.core import up32
from lighthead.kernels.native_layers.transform_chunks import transform_layer
from lighthead.data.captures.selection import select_seed
from lighthead.kernels.seed.seed import seed_native
from lighthead.kernels.rescore.rescore import effective_cap
from lighthead.core.segmented.head import SegmentHead
from lighthead.core.segmented.spec import PLANES,segments
from lighthead.quantization.joint.quant import Objective,fit_base,fit_residual,joint_fit
from lighthead.quantization.objectives.quant import reconstruct
from lighthead.kernels.native_layers.core import unpack
from lighthead.quantization.ablation import fit_proxy,certificate_diagonal,signed_maxabs

class DirectedResidualMetadata(SegmentHead):
    def __init__(self,a,w,l,ngamma,method,policy):
        from humming.layer import HummingLayer
        from humming import ops
        from humming.utils.weight import dequantize_weight
        guard=getattr(a,'memory_guard',None)
        def memory(label=None,*,force=False,report=False):
            if guard is not None:guard.checkpoint(label,force=force,report=report)
        self.a=a;self.w=w.contiguous();self.l=l;self.n,self.d=w.shape;self.method=method;self.planes=[];self.layers=[]
        memory('weight norms',report=True)
        # Keep exactly the previous row groups and norm arithmetic.
        wn=[]
        for ww in w.split(a.batch):
            memory()
            wn.append(norm(ww.float()))
        self.wn=torch.cat(wn);del wn
        self.perm=l.perm;self.g=l.group
        memory('weight validation',force=True)
        self.acc=acc_bound(self.d)
        if w.dtype not in (torch.float16,torch.bfloat16) or not bool(torch.isfinite(w).all()) or self.d<1 or self.n<1:raise ValueError("empty head")
        if w.dtype==torch.bfloat16:
            from lighthead.bounds.bf16 import weight_domain_ok
            if not weight_domain_ok(w):raise ValueError('BF16 weight outside certified experimental domain')
        if not torch.equal(l.diag,torch.ones_like(l.diag)):raise ValueError('native native quantized layer supports original domain only')
        if self.d%self.g or any(k!=hi-lo for _,lo,hi,_,k in l.branches()):raise ValueError('use counts aligned to group and align; no padded native branches')
        if method not in PLANES:raise ValueError(method)
        # Weight-only geometry: norm ordering, residual RMS balance computed from actual base envelope.
        self.segments=segments(policy,len(PLANES[method]));self.policy=policy
        if l.high_count or method=='nested6':raise ValueError('objective quantization supports single unbiased base only')
        # Weight-only proxy, in the exact order of the quantized channels.
        proxy=fit_proxy(ngamma[l.perm],getattr(a,"activation_weighting",True));sigma=a.proxy_sigma[l.perm] if a.proxy_sigma is not None else None
        objective=Objective(proxy,self.g,a.quant_objective,sigma)
        robj=None if a.plane_objective=='legacy' else Objective(proxy,self.g,a.plane_objective)
        branches=list(l.branches());res_sum=torch.zeros(self.d,device=w.device,dtype=torch.float64)
        def make_layer(b,k,n=None):
            layer=HummingLayer(shape_n=self.n if n is None else n,shape_k=k,weight_config={'dtype':f'int{b}','group_size':self.g},torch_dtype=w.dtype).to(w.device)
            sc=layer.weight_schema
            if sc.b_dtype.num_bits!=b or getattr(sc,'has_zero_point',False) or (getattr(sc,'hadamard_block_size',0) or 0)>1:raise ValueError('unsupported native schema')
            return layer
        memory('Humming layer allocation',report=True)
        self.layers=[make_layer(b,k) for _,_,_,b,k in branches]
        memory('base fit',force=True,report=True)
        # Retain packed auxiliary payload only, rebuild weights in batches for metadata.
        configs=list(PLANES[method]);self.configs=configs
        self.joint_stats={};joint_parts=[[] for _ in configs];self.bias=None;bias=[];qns=[[] for _ in branches];plane_parts=[[] for _ in configs];base_meta=[]
        def quant(ww):
            out=[]
            for br in branches:
                x=weight_branch(ww,l,br)
                if a.joint_mode!='none':
                    (q,s,c),res,stats=joint_fit(x,br[3],self.g,objective,a.full_signed,configs,proxy,robj,a.grid,a.iters,a.joint_mode,a.joint_power,a.joint_passes)
                    for j,pair in enumerate(res):joint_parts[j].append(pair)
                    for k,v in stats.items():self.joint_stats[k]=self.joint_stats.get(k,0)+v
                elif getattr(a,"maxabs",False):q,s,c=signed_maxabs(x,br[3],self.g)
                else:q,s,c=fit_base(x,br[3],self.g,objective,a.full_signed,a.grid,a.iters,memory_guard=guard)
                if w.dtype==torch.bfloat16:
                    s=s.to(w.dtype);q=reconstruct(c,s,self.g)
                    if not bool(torch.isfinite(q).all()) or bool((q.abs()>1024).any()):raise ValueError('BF16 decoded base outside arithmetic domain')
                out.append((q,c,s))
            return out,None,None
        def original(q):
            z=torch.empty_like(q);z[:,self.perm]=q;return z
        for st in range(0,self.n,a.batch):
            memory(f'base fit {st}/{self.n}')
            ww=w[st:st+a.batch];qs,b,p=quant(ww);q=torch.cat([z[0] for z in qs],1);qh=q.to(w.dtype).double();bias0=b if b is not None else 0.;e=torch.maximum((ww.double()-original(q+bias0)).abs(),(ww.double()-original(qh+bias0)).abs());res_sum+=e.square().sum(0)
            for j,(layer,(qb,c,s),br) in enumerate(zip(self.layers,qs,branches)):
                raw=ops.pack_weight((c+(1<<(br[3]-1))).contiguous(),br[3]);
                try:decoded=ops.unpack_weight(raw,br[3],dtype=torch.int32)
                except TypeError:decoded=ops.unpack_weight(raw,br[3])
                if not torch.equal(decoded.int(),c+(1<<(br[3]-1))):raise ValueError('pack/unpack mismatch')
                if s.dtype!=w.dtype or layer.weight_scale.dtype!=s.dtype or not bool(torch.isfinite(s).all()) or not bool(torch.isfinite(qb.to(w.dtype)).all()):raise ValueError('invalid base scale/dequant')
                dq=dequantize_weight(raw,s,None,None,layer.weight_schema.b_dtype,packed=True).double()
                if not bool(((dq==qb)|(dq==qb.to(w.dtype).double())).all()):raise ValueError('dequant mismatch')
                layer.weight[st:st+len(ww)].copy_(raw);layer.weight_scale[st:st+len(ww)].copy_(s);qns[j].append(norm(upper_f32(torch.maximum(qb.abs(),qb.to(w.dtype).double().abs()))))
            if b is not None:bias.append((b[:,::self.g]/1.5).half());base_meta.append(up32(b.norm(dim=1)))
            if guard is not None:del qs,q,qh,e,qb,c,s,raw,decoded,dq
            progress=st==0 or (st//a.batch)%16==0 or st+len(ww)==self.n
            memory(f'base fit {st+len(ww)}/{self.n}',report=progress)
            if progress:print(f"[joint quantization] base fit {st+len(ww)}/{self.n}",flush=True)
        memory('base metadata concatenate',force=True,report=True)
        self.qns=[torch.cat(z) for z in qns];self.bias=torch.cat(bias) if bias else None;self.bn=torch.cat(base_meta) if base_meta else None
        if guard is not None:del qns
        er=(res_sum/self.n).sqrt();order=ngamma.abs().argsort(descending=True,stable=True);db=certificate_diagonal(ngamma,er,getattr(a,"diagonal_scaling",True));groups=variable_groups(order,a.bound_size,a.hot,a.hot_size) if a.hot else list(order.split(a.bound_size));self.geom=Geometry('native',groups,db,'global');self.ng=len(groups);self.db32=db.float();self.r0=[];
        # Preserve the exact old variable partition. Pad with sentinel D, not duplicated channels.
        width=max(map(len,groups));self.group_width=width
        self.group_ids=torch.stack([F.pad(z,(0,width-len(z)),value=self.d) for z in groups]).contiguous()
        self.inv_diag=(1/self.db32).contiguous()
        def group_norm(z):
            # Exact power-of-two scaling in FP64, then round each magnitude upward.
            return torch.stack([norm(upper_f32((z[:,ix]*db[ix]).abs())) for ix in groups],dim=1).contiguous()
        proxy_sums=torch.zeros(3,device=w.device,dtype=torch.float64)
        self.holder_tables=None
        if getattr(a,'holder_steps',0):
            from lighthead.quantization.objectives.holder_screen import HolderTables
            self.holder_tables=HolderTables(ngamma,er,self.geom,self.n)
        memory('residual metadata',force=True,report=True)
        for st in range(0,self.n,a.batch):
            memory(f'residual metadata {st}/{self.n}')
            # Decode the already stored raw payload, before Humming transforms it.
            # Never run the expensive search twice or build a bound for different codes.
            ww=w[st:st+a.batch];qs=[]
            for layer,br in zip(self.layers,branches):
                raw=layer.weight[st:st+len(ww)].contiguous();s=layer.weight_scale[st:st+len(ww)]
                try:decoded=ops.unpack_weight(raw,br[3],dtype=torch.int32)
                except TypeError:decoded=ops.unpack_weight(raw,br[3])
                qs.append(reconstruct(decoded.int()-(1<<(br[3]-1)),s,self.g))
            q=torch.cat(qs,1);qh=q.to(w.dtype).double();r=ww.double()-original(q);rh=ww.double()-original(qh);
            def envelope(mag,steps):
                if w.dtype==torch.bfloat16:
                    from lighthead.bounds.bf16 import residual_envelope
                    return residual_envelope(mag,steps)
                return mag
            self.r0.append(group_norm(envelope(torch.maximum(r.abs(),rh.abs()),1)))
            if self.holder_tables is not None:self.holder_tables.add(st,torch.maximum(r.abs(),rh.abs()))
            ep=torch.maximum(r.abs(),rh.abs())*ngamma.abs()
            proxy_sums+=torch.stack([ep.pow(p).sum() for p in (1.5,2.,3.)])
            for i,nb in enumerate(configs):
                if a.joint_mode!='none':
                    packed,sc=joint_parts[i][st//a.batch]
                    c=reconstruct(2*unpack(packed,nb)-((1<<nb)-1),sc,self.g)
                else:packed,sc,c=fit_residual(r[:,self.perm],self.g,nb,proxy,robj,a.grid,a.iters,memory_guard=guard)
                if sc.dtype!=torch.float16 or not bool(torch.isfinite(sc).all()):raise ValueError('invalid residual scale')
                # Reconstruct the actual stored sign payload, not the fitter approximation.
                c=reconstruct(2*unpack(packed,nb)-((1<<nb)-1),sc,self.g)
                c=original(c)
                if w.dtype==torch.bfloat16 and bool((c.abs()>1024).any()):raise ValueError('BF16 residual outside arithmetic domain')
                r=r-c;rh=rh-c;rn=group_norm(envelope(torch.maximum(r.abs(),rh.abs()),i+2));cn=norm(upper_f32(c.abs()));plane_parts[i].append((packed,sc,rn,cn))
            if guard is not None:del qs,q,qh,r,rh,ep,raw,s,decoded,packed,sc,c,rn,cn
            progress=st==0 or (st//a.batch)%16==0 or st+len(ww)==self.n
            memory(f'residual metadata {st+len(ww)}/{self.n}',report=progress)
            if progress:print(f"[joint quantization] residual metadata {st+len(ww)}/{self.n}",flush=True)
        memory('residual metadata concatenate',force=True,report=True)
        self.proxy_moments={f"weighted_l{p:g}_mean_power":float(z)/(self.n*self.d) for p,z in zip((1.5,2.,3.),proxy_sums.tolist())};self.r0=torch.cat(self.r0);self.planes=[(torch.cat([v[0] for v in parts]),torch.cat([v[1] for v in parts]),torch.cat([v[2] for v in parts]),torch.cat([v[3] for v in parts]),nb,1.) for i,(parts,nb) in enumerate(zip(plane_parts,configs))]
        if guard is not None:del plane_parts,joint_parts
        if self.joint_stats:
            count=self.joint_stats['joint_groups'];self.proxy_moments.update(self.joint_stats)
            self.proxy_moments.update(joint_score_before=self.joint_stats['joint_score_before_sum']/count,joint_score_after=self.joint_stats['joint_score_after_sum']/count,joint_improved_fraction=self.joint_stats['joint_improved_groups']/count)
        self.weight_bytes=sum(layer.weight.numel()*layer.weight.element_size()+layer.weight_scale.numel()*layer.weight_scale.element_size() for layer in self.layers)
        if int(getattr(a,'transform_rows',0)):raise ValueError('objective quantization standalone requires transform_rows=0')
        memory('Humming transform',force=True,report=True)
        for layer in self.layers:layer.transform()
        memory('Humming transform complete',report=True)
        self.qn=self.qns[0]
        self.ctas=a.first_ctas
        self.warps=a.warps
        self.sample_k=a.sample_k
        self.pipeline='optimized'
        if not all(bool(torch.isfinite(z).all()) for z in [self.wn,self.qn,self.r0,self.db32,*[p[2] for p in self.planes]]):raise ValueError('invalid strict metadata')
        self.meta_bytes=sum(t.numel()*t.element_size() for t in [self.wn,self.r0,*self.qns]+([self.bias,self.bn] if self.bias is not None else []));self.plane_bytes=[sum(x.numel()*x.element_size() for x in t[:4]) for t in self.planes]
        self.ids=torch.empty(self.n,device=w.device,dtype=torch.int32)
        self.additional_mib=(self.weight_bytes+self.meta_bytes+sum(self.plane_bytes))/2**20

