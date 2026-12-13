"""Standalone head: fixed/fused/hybrid segments with unchanged final rescore."""
import torch
import torch.nn.functional as F
from lighthead.core.residual_base.head import ExperimentalHead
from lighthead.data.geometry_io.bounds import gamma
from lighthead.data.captures.selection import select_seed
from lighthead.kernels.seed.seed import seed_native
from lighthead.kernels.rescore.rescore import effective_cap
from .spec import segments

class SegmentHead(ExperimentalHead):
    def __init__(self,a,w,l,ngamma,method,policy):
        super().__init__(a,w,l,ngamma,method)
        self.segments=segments(policy,len(self.planes));self.policy=policy

    def path(self,x,cap,profile=False):
        import triton as tr
        from lighthead.kernels.rescore.kernels import compact_upper,refine_emit,gather_rows
        from lighthead.data.captures.kernels import finite_arrays
        from lighthead.core.compact.kernels import pack_rows
        from lighthead.core.residual_base.kernels import refine_tiled
        from .kernels import launch
        a=self.a;events=[]
        if a.compact_backend!='stream' or a.rescore_backend!='native_fixed' or a.native_gather!='fused' or a.check_backend!='fused' or a.rounding_guard!='off' or a.initial_backend!='fused':raise RuntimeError('unsupported reference contract')
        def mark(name):
            if profile:
                e=torch.cuda.Event(enable_timing=True);e.record();events.append((name,e))
        mark('start');self._profile_mark=mark if profile else None
        try:hp,center,err,an,upper,lower=self.initial_fused(x)
        finally:self._profile_mark=None
        mark('initial_bounds');hn=x.float().norm();seed=select_seed(center,a.candidates,a.seed_backend);mark('seed_topk')
        v=seed_native(x,self.w,seed,a.seed_rows,a.seed_gather,mark if profile else None);vd=v.float();prod=hn*self.wn[seed]
        t=(vd-(2*gamma(self.d+2)*prod+vd.abs()*2**-10+2**-24)*1.001-1e-5*(1+vd.abs())).half().float().topk(a.sample_k).values[-1:];mark('seed_threshold')
        cap=effective_cap(a,self.n,cap);rows=min(a.native_rows,cap,self.n)
        # Independent lists retained for post-replay audit, never copied in timed graph.
        ids=[self.ids];counts=[torch.zeros(1,device=x.device,dtype=torch.int32)]
        seedmask=torch.zeros(self.n,device=x.device,dtype=torch.bool);seedmask.scatter_(0,seed,True)
        compact_upper[(tr.cdiv(self.n,256),)](upper,seedmask,t,ids[0],counts[0],self.n,256)
        uppers=[upper.clone()] if a.audit_stages else [];mark('initial_mask_compact')
        bad=torch.zeros(1,device=x.device,dtype=torch.int32);traces=[]
        for j,(lo,hi) in enumerate(self.segments):
            src=ids[-1];prev=counts[-1];dst=torch.empty_like(src);nxt=torch.zeros_like(prev)
            ctas=a.first_ctas if j==0 else a.ctas;tile=a.first_tile if j==0 else 1
            trace=None
            if hi-lo==1:
                packed,sc,rn,cn,b,mul=self.planes[lo]
                args=(hp,an,src,prev,packed,sc,rn,cn,center,err,self.wn,upper,t,dst,nxt,self.d,self.g,self.ng,b,mul,gamma(self.d+2*self.d//self.g+16),gamma(self.d+2),tr.next_power_of_2(self.d),tr.next_power_of_2(self.ng),ctas)
                if tile==1:refine_emit[(ctas,)](*args,num_warps=a.warps)
                else:refine_tiled[(ctas,)](*args,tile,num_warps=8)
            else:
                trace=torch.empty_like(src) if a.trace_depth else None
                launch(hp,an,src,prev,self.planes[lo:hi],center,err,self.wn,upper,t,dst,nxt,bad,trace if trace is not None else bad,self.d,self.g,self.ng,ctas,a.warps,a.trace_depth)
            traces.append(trace);ids.append(dst);counts.append(nxt)
            if a.audit_stages:uppers.append(upper.clone())
            mark(f'refine_{lo}_{hi}')
        count=counts[-1];terminal=ids[-1]
        ww=torch.empty((rows,self.d),device=x.device,dtype=self.w.dtype)
        gather_rows[(rows,1)](self.w,terminal,count,ww,self.d,rows,rows,tr.next_power_of_2(self.d),num_warps=4)
        native=F.linear(x,ww).flatten();mark('native_rescore')
        vals=torch.empty((1,a.candidates+rows),device=x.device,dtype=torch.float16);keys=torch.empty(a.candidates+rows,device=x.device,dtype=torch.int64)
        finite_arrays[(tr.cdiv(self.n,1024),)](center,err,upper,lower,bad,self.n,1024)
        pack_rows[(tr.cdiv(a.candidates+rows,128),)](seed,v,terminal,count,native,t,keys,vals,bad,self.n,a.candidates,rows,128)
        good=(bad==0)&(count>=0)&(count<=cap);mark('final_check')
        self.audit_state=(ids,lower,upper,seed,t,center,err,traces,bad)
        if profile:
            events[-1][1].synchronize();self.profile_us={name:prev.elapsed_time(event)*1000 for (_,prev),(name,event) in zip(events,events[1:])}
        return vals,good,counts,uppers,lower,seed,keys
