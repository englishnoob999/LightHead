"""Compact variant of compact head: unchanged candidate selection and native GEMV shapes.
No full vocabulary output on the accepted path.
"""
import torch
import torch.nn.functional as F
from lighthead.kernels.native_layers.native import Head as BaseHead
from lighthead.data.geometry_io.bounds import gamma
from lighthead.data.captures.selection import select_seed
from lighthead.kernels.seed.seed import seed_native
from lighthead.kernels.rescore.rescore import fixed_native,dynamic_native,effective_cap

class CompactHead(BaseHead):
    def coarse(self,x):
        hp,parts=super().coarse(x)
        cb=getattr(self,"_profile_mark",None)
        if cb:cb("coarse")
        return hp,parts

    def initial_fused(self,x):
        import triton as tr
        from lighthead.kernels.rescore.kernels import initial_bounds
        hp,parts=self.coarse(x)
        if len(parts)!=1 or self.bias is not None:raise ValueError('fused bounds support single unbiased branch only')
        center=parts[0];hn=x.float().norm();hpn=hp.float().norm()
        an=self.geom.norms(x.float()/self.db32).float().flatten()
        err=torch.empty_like(center);upper=torch.empty_like(center);lower=torch.empty_like(center)
        initial_bounds[(tr.cdiv(self.n,128),)](center,self.qns[0],self.wn,self.r0,an,hn,hpn,err,upper,lower,self.n,self.ng,gamma(self.d+2*(self.d//self.g)+16),gamma(self.d+2),128,tr.next_power_of_2(self.ng),num_warps=4,enable_fp_fusion=False)
        return hp,center,err,an,upper,lower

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
                    refine_emit[(a.ctas,)](hp,an,ids,count,packed,sc,rn,cn,center,err,self.wn,upper,t,other,new_count,self.d,self.g,self.ng,b,mul,gamma(self.d+2*self.d//self.g+16),gamma(self.d+2),tr.next_power_of_2(self.d),tr.next_power_of_2(self.ng),a.ctas,num_warps=a.warps)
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
        from .kernels import pack_rows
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
