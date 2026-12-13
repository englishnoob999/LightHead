"""Experimental standalone head, derived from lighthead.kernels.native_layers.native and lighthead.core.compact.head.
Preserve the existing conditional error model and qualified native rescore.
Only residual depth/configuration and optional first-plane dispatch differ.
"""
import torch
import torch.nn.functional as F
from lighthead.data.channel_layout.plan import weight_branch
from lighthead.quantization.base.quant import fit_quant
from lighthead.data.geometry_io.bounds import gamma
from lighthead.bounds.geometry.core import Geometry,variable_groups,normal_diag,safe
from lighthead.kernels.native_layers.core import fit_plane,nested6,up32
from lighthead.kernels.native_layers.transform_chunks import transform_layer
from lighthead.data.captures.selection import select_seed
from lighthead.kernels.seed.seed import seed_native
from lighthead.kernels.rescore.rescore import effective_cap
from lighthead.core.compact.head import CompactHead
from .spec import PLANES

class ExperimentalHead(CompactHead):
    def __init__(self,a,w,l,ngamma,method):
        from humming.layer import HummingLayer
        from humming import ops
        from humming.utils.weight import dequantize_weight
        self.a=a;self.w=w.contiguous();self.l=l;self.n,self.d=w.shape;self.method=method;self.planes=[];self.layers=[];self.wn=up32(torch.cat([ww.double().norm(dim=1) for ww in w.split(a.batch)]));self.perm=l.perm;self.g=l.group
        if self.d<1 or self.n<1:raise ValueError("empty head")
        if not torch.equal(l.diag,torch.ones_like(l.diag)):raise ValueError('native native quantized layer supports original domain only')
        if self.d%self.g or any(k!=hi-lo for _,lo,hi,_,k in l.branches()):raise ValueError('use counts aligned to group and align; no padded native branches')
        if method=='nested6' and (l.high_count or l.low_bits!=4):raise ValueError('nested6 is pure INT4 prefix only')
        if method not in PLANES:raise ValueError(method)
        # Weight-only geometry: norm ordering, residual RMS balance computed from actual base envelope.
        branches=list(l.branches());res_sum=torch.zeros(self.d,device=w.device,dtype=torch.float64)
        def make_layer(b,k,n=None):
            layer=HummingLayer(shape_n=self.n if n is None else n,shape_k=k,weight_config={'dtype':f'int{b}','group_size':self.g},torch_dtype=torch.float16).to(w.device)
            sc=layer.weight_schema
            if sc.b_dtype.num_bits!=b or getattr(sc,'has_zero_point',False) or (getattr(sc,'hadamard_block_size',0) or 0)>1:raise ValueError('unsupported native schema')
            return layer
        self.layers=[make_layer(b,k) for _,_,_,b,k in branches]
        # Retain packed auxiliary payload only, rebuild weights in batches for metadata.
        configs=list(PLANES[method]);self.configs=configs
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

    def path(self,x,cap,profile=False):
        import triton as tr
        from lighthead.kernels.native_layers.kernels import compact,refine,final_dot
        a=self.a;events=[]
        def mark(name):
            if profile:
                e=torch.cuda.Event(enable_timing=True);e.record();events.append((name,e))
        mark('start')
        self._profile_mark=mark if profile else None
        try:hp,center,err,an,upper,lower=(self.initial_fused(x) if a.initial_backend=='fused' else self.initial(x))
        finally:self._profile_mark=None
        mark('initial_bounds')
        hn=x.float().norm();seed=select_seed(center,a.candidates,getattr(a,"seed_backend","torch"));mark('seed_topk')
        v=seed_native(x,self.w,seed,getattr(a,"seed_rows",0),getattr(a,"seed_gather","fused"),mark if profile else None);vd=v.float();prod=hn*self.wn[seed]
        t=(vd-(2*gamma(self.d+2)*prod+vd.abs()*2**-10+2**-24)*1.001-1e-5*(1+vd.abs())).half().float().topk(a.sample_k).values[-1:];mark('seed_threshold')
        counts=[];uppers=[upper.clone()] if a.audit_stages else []
        ids=self.ids
        if a.compact_backend=='stream':
            from lighthead.kernels.rescore.kernels import compact_upper,refine_emit
            seedmask=torch.zeros(self.n,device=x.device,dtype=torch.bool);seedmask.scatter_(0,seed,True)
            count=torch.zeros(1,device=x.device,dtype=torch.int32)
            compact_upper[(tr.cdiv(self.n,256),)](upper,seedmask,t,ids,count,self.n,256)
            mark('initial_mask_compact')
            if self.planes:
                other=torch.empty_like(ids)
                for i,(packed,sc,rn,cn,b,mul) in enumerate(self.planes):
                    counts.append(count);new_count=torch.zeros_like(count)
                    ctas=a.first_ctas if i==0 else a.ctas
                    tile=a.first_tile if i==0 else 1
                    args=(hp,an,ids,count,packed,sc,rn,cn,center,err,self.wn,upper,t,other,new_count,self.d,self.g,self.ng,b,mul,gamma(self.d+2*self.d//self.g+16),gamma(self.d+2),tr.next_power_of_2(self.d),tr.next_power_of_2(self.ng),ctas)
                    if tile==1:
                        refine_emit[(ctas,)](*args,num_warps=a.warps)
                    else:
                        from .kernels import refine_tiled
                        refine_tiled[(ctas,)](*args,tile,num_warps=8)
                    if a.audit_stages:uppers.append(upper.clone())
                    ids,other=other,ids;count=new_count;mark(f'refine_emit_{i}')
            counts.append(count)
        else:
            alive=(upper>=t)|~torch.isfinite(upper);alive.scatter_(0,seed,False)
            def compact_now():
                count=torch.zeros(1,device=x.device,dtype=torch.int32);compact[(tr.cdiv(self.n,256),)](alive,ids,count,self.n,256);return count
            mark('initial_mask')
            for i,(packed,sc,rn,cn,b,mul) in enumerate(self.planes):
                count=compact_now();counts.append(count);mark(f'compact_{i}')
                refine[(a.ctas,)](hp,an,ids,count,packed,sc,rn,cn,center,err,self.wn,alive,upper,t,self.n,self.d,self.g,self.ng,b,mul,gamma(self.d+2*self.d//self.g+16),gamma(self.d+2),tr.next_power_of_2(self.d),tr.next_power_of_2(self.ng),a.ctas,num_warps=a.warps)
                if a.audit_stages:uppers.append(upper.clone())
                mark(f'refine_{i}')
            count=compact_now();counts.append(count);mark('final_compact')
        # Same fixed native gather and F.linear as lighthead.kernels.rescore.fixed_native, without scatter.
        if a.rescore_backend!='native_fixed' or a.native_gather!='fused' or a.check_backend!='fused' or a.rounding_guard!='off':
            raise RuntimeError('compact sampler supports only the qualified conditional fallback fixed native path')
        from lighthead.kernels.rescore.kernels import gather_rows
        from lighthead.data.captures.kernels import finite_arrays
        from lighthead.core.compact.kernels import pack_rows
        cap=effective_cap(a,self.n,cap);rows=min(a.native_rows,cap,self.n)
        ww=torch.empty((rows,self.d),device=x.device,dtype=self.w.dtype)
        gather_rows[(rows,1)](self.w,ids,count,ww,self.d,rows,rows,tr.next_power_of_2(self.d),num_warps=4)
        native=F.linear(x,ww).flatten()
        vals=torch.empty((1,a.candidates+rows),device=x.device,dtype=torch.float16)
        keys=torch.empty(a.candidates+rows,device=x.device,dtype=torch.int64)
        bad=torch.zeros(1,device=x.device,dtype=torch.int32)
        finite_arrays[(tr.cdiv(self.n,1024),)](center,err,upper,lower,bad,self.n,1024)
        pack_rows[(tr.cdiv(a.candidates+rows,128),)](seed,v,ids,count,native,t,keys,vals,bad,self.n,a.candidates,rows,128)
        good=(bad==0)&(count>=0)&(count<=cap)
        mark('final_check')
        if profile:
            events[-1][1].synchronize();self.profile_us={name:prev.elapsed_time(event)*1000 for (_,prev),(name,event) in zip(events,events[1:])}
        return vals,good,counts,uppers,lower,seed,keys
