"""Offline scale optimization; reuse fused residual runtime fused path unchanged."""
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
from lighthead.quantization.joint.quant import Objective, fit_base, fit_residual, joint_fit
from lighthead.quantization.objectives.quant import reconstruct
from lighthead.kernels.native_layers.core import unpack

class TunedHead(SegmentHead):
    def __init__(self,a,w,l,ngamma,method,policy):
        from humming.layer import HummingLayer
        from humming import ops
        from humming.utils.weight import dequantize_weight
        self.a=a;self.w=w.contiguous();self.l=l;self.n,self.d=w.shape;self.method=method;self.planes=[];self.layers=[];self.wn=up32(torch.cat([ww.double().norm(dim=1) for ww in w.split(a.batch)]));self.perm=l.perm;self.g=l.group
        if self.d<1 or self.n<1:raise ValueError("empty head")
        if not torch.equal(l.diag,torch.ones_like(l.diag)):raise ValueError('native native quantized layer supports original domain only')
        if self.d%self.g or any(k!=hi-lo for _,lo,hi,_,k in l.branches()):raise ValueError('use counts aligned to group and align; no padded native branches')
        if method not in PLANES:raise ValueError(method)
        # Weight-only geometry: norm ordering, residual RMS balance computed from actual base envelope.
        self.segments=segments(policy,len(PLANES[method]));self.policy=policy
        if l.high_count or method=='nested6':raise ValueError('objective quantization supports single unbiased base only')
        # Weight-only proxy, in the exact order of the quantized channels.
        proxy=ngamma[l.perm];sigma=a.proxy_sigma[l.perm] if a.proxy_sigma is not None else None
        objective=Objective(proxy,self.g,a.quant_objective,sigma)
        robj=None if a.plane_objective=='legacy' else Objective(proxy,self.g,a.plane_objective)
        branches=list(l.branches());res_sum=torch.zeros(self.d,device=w.device,dtype=torch.float64)
        def make_layer(b,k,n=None):
            layer=HummingLayer(shape_n=self.n if n is None else n,shape_k=k,weight_config={'dtype':f'int{b}','group_size':self.g},torch_dtype=torch.float16).to(w.device)
            sc=layer.weight_schema
            if sc.b_dtype.num_bits!=b or getattr(sc,'has_zero_point',False) or (getattr(sc,'hadamard_block_size',0) or 0)>1:raise ValueError('unsupported native schema')
            return layer
        self.layers=[make_layer(b,k) for _,_,_,b,k in branches]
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
                else:q,s,c=fit_base(x,br[3],self.g,objective,a.full_signed,a.grid,a.iters)
                out.append((q,c,s))
            return out,None,None
        def original(q):
            z=torch.empty_like(q);z[:,self.perm]=q;return z
        for st in range(0,self.n,a.batch):
            ww=w[st:st+a.batch];qs,b,p=quant(ww);q=torch.cat([z[0] for z in qs],1);qh=q.half().double();bias0=b if b is not None else 0.;e=torch.maximum((ww.double()-original(q+bias0)).abs(),(ww.double()-original(qh+bias0)).abs());res_sum+=e.square().sum(0)
            for j,(layer,(qb,c,s),br) in enumerate(zip(self.layers,qs,branches)):
                raw=ops.pack_weight((c+(1<<(br[3]-1))).contiguous(),br[3]);
                try:decoded=ops.unpack_weight(raw,br[3],dtype=torch.int32)
                except TypeError:decoded=ops.unpack_weight(raw,br[3])
                if not torch.equal(decoded.int(),c+(1<<(br[3]-1))):raise ValueError('pack/unpack mismatch')
                if st==0:
                    dq=dequantize_weight(raw,s,None,None,layer.weight_schema.b_dtype,packed=True).double()
                    if not (torch.equal(dq,qb) or torch.equal(dq,qb.half().double())):raise ValueError('dequant mismatch')
                layer.weight[st:st+len(ww)].copy_(raw);layer.weight_scale[st:st+len(ww)].copy_(s);qns[j].append(up32(torch.maximum(qb.abs(),qb.half().double().abs()).norm(dim=1)))
            if b is not None:bias.append((b[:,::self.g]/1.5).half());base_meta.append(up32(b.norm(dim=1)))
            if st==0 or (st//a.batch)%16==0 or st+len(ww)==self.n:print(f"[joint quantization] base fit {st+len(ww)}/{self.n}",flush=True)
        self.qns=[torch.cat(z) for z in qns];self.bias=torch.cat(bias) if bias else None;self.bn=torch.cat(base_meta) if base_meta else None
        er=(res_sum/self.n).sqrt();order=ngamma.abs().argsort(descending=True,stable=True);db=normal_diag((safe(ngamma.abs())/safe(er)).sqrt());groups=variable_groups(order,a.bound_size,a.hot,a.hot_size) if a.hot else list(order.split(a.bound_size));self.geom=Geometry('native',groups,db,'global');self.ng=len(groups);self.db32=db.float();self.r0=[];proxy_sums=torch.zeros(3,device=w.device,dtype=torch.float64)
        self.holder_tables=None
        if getattr(a,'holder_steps',0):
            from lighthead.quantization.objectives.holder_screen import HolderTables
            self.holder_tables=HolderTables(ngamma,er,self.geom,self.n,getattr(a,'holder_residual_norms',None))
        for st in range(0,self.n,a.batch):
            # Decode the already stored raw payload, before Humming transforms it.
            # Never run the expensive search twice or build a bound for different codes.
            ww=w[st:st+a.batch];qs=[]
            for layer,br in zip(self.layers,branches):
                raw=layer.weight[st:st+len(ww)].contiguous();s=layer.weight_scale[st:st+len(ww)]
                try:decoded=ops.unpack_weight(raw,br[3],dtype=torch.int32)
                except TypeError:decoded=ops.unpack_weight(raw,br[3])
                qs.append(reconstruct(decoded.int()-(1<<(br[3]-1)),s,self.g))
            q=torch.cat(qs,1);qh=q.half().double();r=ww.double()-original(q);rh=ww.double()-original(qh);self.r0.append(up32(self.geom.norms(torch.maximum(r.abs(),rh.abs())*db)))
            if self.holder_tables is not None:self.holder_tables.add(st,torch.maximum(r.abs(),rh.abs()))
            ep=torch.maximum(r.abs(),rh.abs())*ngamma.abs()
            proxy_sums+=torch.stack([ep.pow(p).sum() for p in (1.5,2.,3.)])
            for i,nb in enumerate(configs):
                if a.joint_mode!='none':
                    packed,sc=joint_parts[i][st//a.batch]
                    c=reconstruct(2*unpack(packed,nb)-((1<<nb)-1),sc,self.g)
                else:packed,sc,c=fit_residual(r[:,self.perm],self.g,nb,proxy,robj,a.grid,a.iters)
                c=original(c)
                r=r-c;rh=rh-c;rn=up32(self.geom.norms(torch.maximum(r.abs(),rh.abs())*db));cn=up32(c.norm(dim=1));plane_parts[i].append((packed,sc,rn,cn))
            if st==0 or (st//a.batch)%16==0 or st+len(ww)==self.n:print(f"[joint quantization] residual metadata {st+len(ww)}/{self.n}",flush=True)
        self.proxy_moments={f"weighted_l{p:g}_mean_power":float(z)/(self.n*self.d) for p,z in zip((1.5,2.,3.),proxy_sums.tolist())};self.r0=torch.cat(self.r0);self.planes=[(torch.cat([v[0] for v in parts]),torch.cat([v[1] for v in parts]),torch.cat([v[2] for v in parts]),torch.cat([v[3] for v in parts]),nb,1.) for i,(parts,nb) in enumerate(zip(plane_parts,configs))]
        if self.joint_stats:
            count=self.joint_stats['joint_groups'];self.proxy_moments.update(self.joint_stats)
            self.proxy_moments.update(joint_score_before=self.joint_stats['joint_score_before_sum']/count,joint_score_after=self.joint_stats['joint_score_after_sum']/count,joint_improved_fraction=self.joint_stats['joint_improved_groups']/count)
        self.weight_bytes=sum(layer.weight.numel()*layer.weight.element_size()+layer.weight_scale.numel()*layer.weight_scale.element_size() for layer in self.layers)
        if int(getattr(a,'transform_rows',0)):raise ValueError('objective quantization standalone requires transform_rows=0')
        for layer in self.layers:layer.transform()
        self.meta_bytes=sum(t.numel()*t.element_size() for t in [self.wn,self.r0,*self.qns]+([self.bias,self.bn] if self.bias is not None else []));self.plane_bytes=[sum(x.numel()*x.element_size() for x in t[:4]) for t in self.planes]
        self.ids=torch.empty(self.n,device=w.device,dtype=torch.int32)

