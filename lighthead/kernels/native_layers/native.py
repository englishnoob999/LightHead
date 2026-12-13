import torch

import torch.nn.functional as F

from lighthead.data.channel_layout.plan import weight_branch

from lighthead.quantization.base.quant import fit_quant

from lighthead.data.geometry_io.bounds import gamma

from lighthead.bounds.geometry.core import Geometry, variable_groups, normal_diag, safe

from .core import fit_plane, nested6, up32

from .transform_chunks import transform_layer

class Head:
    def __init__(self,a,w,l,ngamma,method):
        from humming.layer import HummingLayer
        from humming import ops
        from humming.utils.weight import dequantize_weight
        self.a=a;self.w=w.contiguous();self.l=l;self.n,self.d=w.shape;self.method=method;self.planes=[];self.layers=[];self.wn=up32(torch.cat([ww.double().norm(dim=1) for ww in w.split(a.batch)]));self.perm=l.perm;self.g=l.group
        if self.d<1 or self.n<1:raise ValueError("empty head")
        if not torch.equal(l.diag,torch.ones_like(l.diag)):raise ValueError('native native quantized layer supports original domain only')
        if self.d%self.g or any(k!=hi-lo for _,lo,hi,_,k in l.branches()):raise ValueError('use counts aligned to group and align; no padded native branches')
        if method=='nested6' and (l.high_count or l.low_bits!=4):raise ValueError('nested6 is pure INT4 prefix only')
        if method not in ('none','residual1','residual2','direct2','nested6'):raise ValueError(method)
        # Weight-only geometry: norm ordering, residual RMS balance computed from actual base envelope.
        branches=list(l.branches());res_sum=torch.zeros(self.d,device=w.device,dtype=torch.float64)
        def make_layer(b,k,n=None):
            layer=HummingLayer(shape_n=self.n if n is None else n,shape_k=k,weight_config={'dtype':f'int{b}','group_size':self.g},torch_dtype=torch.float16).to(w.device)
            sc=layer.weight_schema
            if sc.b_dtype.num_bits!=b or getattr(sc,'has_zero_point',False) or (getattr(sc,'hadamard_block_size',0) or 0)>1:raise ValueError('unsupported native schema')
            return layer
        self.layers=[make_layer(b,k) for _,_,_,b,k in branches]
        # Retain packed auxiliary payload only, rebuild weights in batches for metadata.
        configs={'none':[], 'residual1':[1], 'residual2':[1,1], 'direct2':[2], 'nested6':[1,1]}[method];self.configs=configs
        self.bias=None;bias=[];qns=[[] for _ in branches];plane_parts=[[] for _ in configs];base_meta=[]
        def quant(ww):
            if method=='nested6':
                x=ww[:,l.perm].double();q6,c,s,q,b,p=nested6(x,self.g,a.grid,a.iters);return [(q,c,s)],b,p
            out=[]
            for br in branches:
                x=weight_branch(ww,l,br);q,s,c=fit_quant(x,br[3],self.g,l.mode if br[0]=='low' else 'max',grid=a.grid,iters=a.iters,return_codes=True);out.append((q,c,s))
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
        self.qns=[torch.cat(z) for z in qns];self.bias=torch.cat(bias) if bias else None;self.bn=torch.cat(base_meta) if base_meta else None
        er=(res_sum/self.n).sqrt();order=ngamma.abs().argsort(descending=True,stable=True);db=normal_diag((safe(ngamma.abs())/safe(er)).sqrt());groups=variable_groups(order,a.bound_size,a.hot,a.hot_size) if a.hot else list(order.split(a.bound_size));self.geom=Geometry('native',groups,db,'global');self.ng=len(groups);self.db32=db.float();self.r0=[]
        for st in range(0,self.n,a.batch):
            ww=w[st:st+a.batch];qs,b,p=quant(ww);q=torch.cat([z[0] for z in qs],1);qh=q.half().double();bias0=b if b is not None else 0.;r=ww.double()-original(q+bias0);rh=ww.double()-original(qh+bias0);self.r0.append(up32(self.geom.norms(torch.maximum(r.abs(),rh.abs())*db)))
            for i,nb in enumerate(configs):
                if p is not None:packed,sc,mul,c=p[i];c=original(c)
                else:
                    packed,sc,c=fit_plane(r[:,self.perm],self.g,nb,ngamma[self.perm]);mul=1.;c=original(c)
                r=r-c;rh=rh-c;rn=up32(self.geom.norms(torch.maximum(r.abs(),rh.abs())*db));cn=up32(c.norm(dim=1));plane_parts[i].append((packed,sc,rn,cn))
        self.r0=torch.cat(self.r0);self.planes=[(torch.cat([v[0] for v in parts]),torch.cat([v[1] for v in parts]),torch.cat([v[2] for v in parts]),torch.cat([v[3] for v in parts]),nb,([1.,.5][i] if method=='nested6' else 1.)) for i,(parts,nb) in enumerate(zip(plane_parts,configs))]
        self.weight_bytes=sum(layer.weight.numel()*layer.weight.element_size()+layer.weight_scale.numel()*layer.weight_scale.element_size() for layer in self.layers)
        # Optional N-axis split for low-peak live initialization. Native benchmarks
        # keep the original single-layer path unless explicitly requested.
        transform_rows=int(getattr(a,'transform_rows',0))
        if transform_rows:
            # Loop locals can retain the last raw layer/quantization batch.
            del layer, ww, qs, q, qh, r, rh, plane_parts, qns, bias, base_meta
            if torch.cuda.is_available() and w.is_cuda:
                torch.cuda.synchronize(w.device)
                torch.cuda.empty_cache()
            def progress(done,total):
                if done==total or done==min(transform_rows,total) or done%(8*transform_rows)==0:
                    print(f'[weight transform] transformed vocabulary rows {done}/{total}',flush=True)
            self.layers=[transform_layer(raw,self.n,transform_rows,lambda n,b=b,k=k:make_layer(b,k,n),progress=progress) for raw,(_,_,_,b,k) in zip(self.layers,branches)]
        else:
            for layer in self.layers:layer.transform()
        self.meta_bytes=sum(t.numel()*t.element_size() for t in [self.wn,self.r0,*self.qns]+([self.bias,self.bn] if self.bias is not None else []));self.plane_bytes=[sum(x.numel()*x.element_size() for x in t[:4]) for t in self.planes]
        self.ids=torch.empty(self.n,device=w.device,dtype=torch.int32)
    def coarse(self,x):
        hp=x[:,self.perm].contiguous();parts=[layer(hp[:,lo:hi].contiguous())[:,:self.n].float().flatten() for layer,(_,lo,hi,_,_) in zip(self.layers,self.l.branches())];return hp,parts
    def initial(self,x):
        hp,parts=self.coarse(x);hn=x.float().norm();center=sum(parts);err=torch.zeros_like(center)
        for y,qn,(_,lo,hi,_,k) in zip(parts,self.qns,self.l.branches()):err=err+gamma(k+2*(k//self.g)+16)*hp[:,lo:hi].float().norm()*qn+y.abs()*2**-10+2**-24
        if self.bias is not None:
            b=1.5*(hp.float().reshape(1,-1,self.g).sum(-1)@self.bias.float().T).flatten();center=center+b;err=err+gamma(self.d+2*self.d//self.g+16)*hn*self.bn
        err=err+1e-6*(1+sum(y.abs() for y in parts)+center.abs());an=self.geom.norms(x.float()/self.db32).float().flatten();rad=an@self.r0.T;stock=gamma(self.d+2)*hn*self.wn;total=(err+rad+stock)*1.001+1e-5*(1+center.abs());upper=(center+total).half().float();lower=(center-total).half().float();return hp,center,err,an,upper,lower
    def path(self,x,cap):
        import triton as tr
        from .kernels import compact,refine,final_dot
        a=self.a;hp,center,err,an,upper,lower=self.initial(x);hn=x.float().norm();seed=center.topk(a.candidates).indices;v=F.linear(x,self.w.index_select(0,seed)).flatten();vd=v.float();prod=hn*self.wn[seed];t=(vd-(2*gamma(self.d+2)*prod+vd.abs()*2**-10+2**-24)*1.001-1e-5*(1+vd.abs())).half().float().topk(a.sample_k).values[-1:];alive=(upper>=t)|~torch.isfinite(upper);alive.scatter_(0,seed,False);counts=[];uppers=[upper.clone()] if a.audit_stages else []
        def compact_now():
            count=torch.zeros(1,device=x.device,dtype=torch.int32);compact[(tr.cdiv(self.n,256),)](alive,self.ids,count,self.n,256);return count
        for packed,sc,rn,cn,b,mul in self.planes:
            count=compact_now();counts.append(count);refine[(a.ctas,)](hp,an,self.ids,count,packed,sc,rn,cn,center,err,self.wn,alive,upper,t,self.n,self.d,self.g,self.ng,b,mul,gamma(self.d+2*self.d//self.g+16),gamma(self.d+2),tr.next_power_of_2(self.d),tr.next_power_of_2(self.ng),a.ctas,num_warps=a.warps)
            if a.audit_stages:uppers.append(upper.clone())
        count=compact_now();counts.append(count);out=torch.full((self.n,),-torch.inf,device=x.device,dtype=torch.float16);out.scatter_(0,seed,v);final_dot[(a.ctas,)](x,self.w,self.ids,count,out,self.d,tr.next_power_of_2(self.d),cap,a.ctas,num_warps=a.warps);good=(count<=cap)&torch.isfinite(center).all()&torch.isfinite(v).all()&torch.isfinite(t).all();return out,good,counts,uppers,lower,seed


