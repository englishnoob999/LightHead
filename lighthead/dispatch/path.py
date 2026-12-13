"""conditional dispatch flat shared IF: alias compact storage; one common candidate fallback.
No changes to candidate proof, selected GEMM, or compact sampler.
"""
import torch
import torch.nn.functional as F
import triton as tr
import triton.language as tl
from lighthead.core.batch.path import BatchPath
from lighthead.core.metadata.path import ProgressiveSamplingPath
from lighthead.core.metadata.kernels import pack_union,pack_m1
from lighthead.bounds.screening.kernels import union_compact,fallback_flag
from lighthead.kernels.final_pack.kernels import pack_final
from lighthead.bounds.directed.kernels import native_rows
from lighthead.sampling.sampler import BatchSampler
from lighthead.sampling.sampler_kernels import certify_rows,sample_rows
from lighthead.sampling import kernels as sk
from lighthead.native.precision.guard import fp32
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature

@tr.jit
def plan(Count,OK,Force,Bad,Enabled,Flags,N:tl.constexpr,CAPS:tl.constexpr):
    c=tl.load(Count);good=(c>=0)&(c<=N)&tl.load(OK).to(tl.int1)&~tl.load(Force).to(tl.int1)&(tl.load(Bad)==0)
    claimed=tl.full((),False,tl.int1)
    for i in tl.static_range(len(CAPS)):
        take=good&~claimed&tl.load(Enabled+i).to(tl.int1)&(c<=CAPS[i])
        tl.store(Flags+i,take);claimed=claimed|take

@tr.jit
def account(Route,Used,Count,Routes,Selected,Fast,CandidateSum,CandidateMax,CAPS:tl.constexpr):
    r=tl.load(Route);c=tl.load(Used);n=tl.load(Count).to(tl.int64)
    tl.atomic_add(Routes+r,1,sem='relaxed')
    # slot 0 = no sparse head selected; remaining slots correspond to caps.
    slot=tl.full((),0,tl.int32)
    for i in tl.static_range(len(CAPS)):
        slot=tl.where(c==CAPS[i],i+1,slot)
    tl.atomic_add(Selected+slot,1,sem='relaxed')
    if r==0:tl.atomic_add(Fast+slot,1,sem='relaxed')
    tl.atomic_add(CandidateSum,tl.maximum(n,0),sem='relaxed')
    tl.atomic_max(CandidateMax,tl.maximum(n,0),sem='relaxed')


@tr.jit
def pad_selected(Keys,Scaled,Used,OutKeys,OutScaled,N:tl.constexpr,CAPMAX:tl.constexpr,B:tl.constexpr):
    t=tl.program_id(1);j=tl.program_id(0)*B+tl.arange(0,B);c=tl.load(Used)
    good=(c>0)&(c<=CAPMAX)&(j<c)
    k=tl.load(Keys+t*c+j,good,N);v=tl.load(Scaled+t*c+j,good,-float('inf'))
    tl.store(OutKeys+t*CAPMAX+j,k,j<CAPMAX)
    tl.store(OutScaled+t*CAPMAX+j,v,j<CAPMAX)


class SharedConditionalPath(ProgressiveSamplingPath):
    def __init__(self,head,x,caps,seed_count,policy,layout,p,temp,fp64=False,graph=True,enabled=None):
        self.policy=policy;self.layout=layout
        if enabled is not None and not set(enabled).issubset(caps):raise ValueError('unknown enabled capacity')
        self.active_caps=sorted(set(caps if enabled is None else enabled))
        if not self.active_caps:raise ValueError('no enabled capacity')
        self.capmax=max(self.active_caps);m=x.shape[0];n=head.n;dev=x.device
        self.legacy=True;self.head_only=False
        # Each capacity view has its original contiguous (M,C) stride. Exactly
        # one branch executes per replay, so these views may alias the same storage.
        self.shared_keys=torch.full((m*self.capmax,),n,device=dev,dtype=torch.int32)
        self.shared_values=torch.full((m*self.capmax,),-torch.inf,device=dev,dtype=x.dtype)
        self.shared_scaled=torch.full((m*self.capmax,),-torch.inf,device=dev,dtype=torch.float32)
        self._keys={c:self.shared_keys[:m*c].view(m,c) for c in self.active_caps}
        self._values={c:self.shared_values[:m*c].view(m,c) for c in self.active_caps}
        self.samplers={c:BatchSampler(m,n,c,dev,head.sample_k,p,temp,fp64) for c in self.active_caps}
        for c,s in self.samplers.items():s.scaled=self.shared_scaled[:m*c].view(m,c)
        self.sampler=self.samplers[self.capmax]
        # Only touched inside the rare candidate-native branch. Padding is
        # (invalid ID, -inf), so cannot create a finite split tie.
        self.padded_keys=torch.empty((m,self.capmax),device=dev,dtype=torch.int32)
        self.padded_scaled=torch.empty((m,self.capmax),device=dev,dtype=torch.float32)
        self._materializers={c:s.materialize for c,s in self.samplers.items()}
        # Only capacity-dependent scaled buffers differ. The native sampler and
        # final output are common, including RNG state and temperature.
        for s in self.samplers.values():
            for name in ('mapping','seeds','pos','temperature','K','P','filtered','threshold','good','reason','force','token','route'):
                setattr(s,name,getattr(self.sampler,name))
        self.sampler.materialize=lambda keys:self._materializers[self.audit_capacity()](keys)
        self.enabled=torch.ones(len(self.active_caps),device=dev,dtype=torch.bool)
        self.route_counts=torch.zeros(5,device=dev,dtype=torch.int64)
        self.capacity_counts=torch.zeros(len(caps)+1,device=dev,dtype=torch.int64)
        self.capacity_fast_counts=torch.zeros_like(self.capacity_counts)
        self.candidate_sum=torch.zeros(1,device=dev,dtype=torch.int64);self.candidate_max=torch.zeros_like(self.candidate_sum)
        BatchPath.__init__(self,head,x,'union',caps,{c:m for c in self.active_caps},seed_count,graph)
        self.reset_stats()

    def reset_stats(self):
        for t in (self.route_counts,self.capacity_counts,self.capacity_fast_counts,self.candidate_sum,self.candidate_max):t.zero_()

    def audit_capacity(self):
        # Only used by host-side audit / mismatch dump, NEVER by replay.
        c=int(self.used_capacity[0].item())
        return c if c in self._keys else self.capmax

    @property
    def keys(self):return self._keys[self.audit_capacity()]
    @property
    def values(self):return self._values[self.audit_capacity()]

    def head_output(self):
        if int(self.route.item())==0:return self.y.clone()
        c=self.audit_capacity();out=torch.full_like(self.y,-torch.inf)
        sk.scatter[(tr.cdiv(c,128),self.m)](self._keys[c],self._values[c],out,self.n,c,128,num_warps=4)
        return out

    def execute(self,if_body,warm=False):
        x=self.x;h=self.head;m=self.m;n=self.n;dev=x.device;capmax=self.capmax;samp=self.sampler
        # The original seed GEMM has its own independently qualified shape.
        # Final capacity may be smaller than M*seed_count when rows overlap.
        s=h.candidates(x,self.seed_cap,self.seed_count);self.state=s;bad=s['bad'].clone();self.bad=bad
        self.route.zero_();self.used_capacity.zero_();samp.route.zero_();samp.reason.fill_(3)
        ui=torch.empty(capmax,device=dev,dtype=torch.int32);uc=torch.zeros(1,device=dev,dtype=torch.int32)
        if m==1:pack_final[(tr.cdiv(capmax,128),)](s['seed'],s['terminal_lists'][0],s['terminal'],s['mask'],ui,uc,bad,n,self.seed_count,capmax,128,num_warps=4)
        else:union_compact[(tr.cdiv(n,256),)](s['mask'],ui,uc,bad,n,m,tr.next_power_of_2(m),capmax,256,num_warps=4)
        self.packed_ids=ui;self.packed_count=uc
        flags=torch.empty(len(self.active_caps),device=dev,dtype=torch.bool)
        plan[(1,)](uc,s['ok'],self.force,bad,self.enabled,flags,n,tuple(self.active_caps),num_warps=1)
        # All GPU conditions are flat, not nested CUDA conditional graphs.
        for i,c in enumerate(self.active_caps):
            def head_branch(c=c):
                keys=self._keys[c];valsout=self._values[c]
                if m==1 and self.policy=='qualified':
                    vals=h.native_linear(x,self.gather(s['terminal_lists'][0],s['terminal'],c,bad))
                    pack_m1[(tr.cdiv(c,128),)](s['seed'],s['seed_values'],s['terminal_lists'][0],s['terminal'],vals,keys,valsout,bad,n,self.seed_count,c,c,128,num_warps=4)
                else:
                    vals=h.native_linear(x,self.gather(ui,uc,c,bad))
                    if self.policy=='interval':native_rows[(c,m)](x,h.w,h.wn,s['hn'],ui,uc,s['mask'],vals,bad,bad,bad,n,self.d,c,h.acc,tr.next_power_of_2(self.d),False,True,num_warps=4,enable_fp_fusion=False)
                    pack_union[(tr.cdiv(c,128),m)](ui,uc,vals,s['mask'],keys,valsout,bad,n,c,c,128,num_warps=4)
                self.route.fill_(1);self.used_capacity[0].fill_(c)
                if len(self.active_caps)==1:return # use original one-cap sampler below
                q=self.samplers[c];q.scaled.copy_(valsout)
                if q.temp!=1.:apply_temperature(q.scaled,q.mapping,q.temperature)
                b=tr.next_power_of_2(c)
                # A pack failure never reaches the compact sampler as a valid head.
                good=(bad[0]==0).reshape(())
                certify_rows[(m,)](q.scaled,keys,good,q.force,q.threshold,q.good,q.reason,c,n,q.k,q.p,fp32(1.-q.p),b,num_warps=4,enable_fp_fusion=False)
                sample_rows[(m,)](q.scaled,keys,q.threshold,q.good,q.mapping,q.seeds,q.pos,q.token,c,n,b,q.fp64,num_warps=4)
            if_body(flags[i],head_branch)
        def fallback():self.y.copy_(F.linear(x,h.w));self.route.zero_();self.used_capacity.zero_()
        flag=torch.empty((),device=dev,dtype=torch.bool);fallback_flag[(1,)](self.route,bad,flag,num_warps=1);if_body(flag,fallback)
        head_good=self.route==1
        if len(self.active_caps)==1:
            c=self.active_caps[0]
            samp.execute(self._keys[c],self._values[c],head_good,self.y,lambda:F.linear(x,h.w),if_body)
            account[(1,)](samp.route,self.used_capacity,uc,self.route_counts,self.capacity_counts,self.capacity_fast_counts,self.candidate_sum,self.candidate_max,tuple(self.native),num_warps=1)
            return samp.token
        candidate=head_good&(samp.reason==1).any()&(samp.reason!=4).all()
        def candidate_native():
            # Convert runtime row stride into a fixed padded layout only here.
            # No host read, no capacity-specific conditional nodes or fast-path copy.
            pad_selected[(tr.cdiv(capmax,128),m)](self.shared_keys,self.shared_scaled,self.used_capacity,self.padded_keys,self.padded_scaled,n,capmax,128,num_warps=4)
            samp.filtered.fill_(-torch.inf)
            sk.scatter[(tr.cdiv(capmax,128),m)](self.padded_keys,self.padded_scaled,samp.filtered,n,capmax,128,num_warps=4)
            samp.native(samp.filtered,already_scaled=True)
            vs,perm=self.padded_scaled.sort(dim=1);ids=self.padded_keys.gather(1,perm).long();valid=(ids>=0)&(ids<n)
            kept=torch.isfinite(samp.filtered.gather(1,ids.clamp(0,n-1)))&valid
            split=((vs[:,1:]==vs[:,:-1])&torch.isfinite(vs[:,1:])&(kept[:,1:]!=kept[:,:-1])).any()
            samp.route.copy_(torch.where(split,2,1))
        if_body(candidate,candidate_native)
        def full_head():samp.native(self.y);samp.route.fill_(3)
        def full_recompute():samp.native(F.linear(x,h.w));samp.route.copy_(torch.where(samp.route==2,2,4))
        if_body(~head_good,full_head)
        if_body(head_good&((samp.reason==4).any()|(samp.route==2)),full_recompute)
        account[(1,)](samp.route,self.used_capacity,uc,self.route_counts,self.capacity_counts,self.capacity_fast_counts,self.candidate_sum,self.candidate_max,tuple(self.native),num_warps=1)
        return samp.token


def probe_pad(m,caps,n,device):
    """GPU preflight: different runtime strides on the same shared storage.
    Includes zero capacity, and poisoned tail memory, to catch stale-slot reads.
    """
    mx=max(caps);keys=torch.empty(m*mx,device=device,dtype=torch.int32);scaled=torch.empty(m*mx,device=device,dtype=torch.float32)
    outk=torch.empty((m,mx),device=device,dtype=torch.int32);outv=torch.empty((m,mx),device=device,dtype=torch.float32);used=torch.zeros(m,device=device,dtype=torch.int32)
    for c in [mx,*sorted(caps),0,mx+1]:
        keys.fill_(-123);scaled.fill_(123456.);used[0].fill_(c)
        expected_k=torch.full_like(outk,n);expected_v=torch.full_like(outv,-torch.inf)
        if 0<c<=mx:
            k=(torch.arange(m*c,device=device,dtype=torch.int32)%n).view(m,c);v=(k.float()*.125-3.).contiguous()
            keys[:m*c].copy_(k.flatten());scaled[:m*c].copy_(v.flatten());expected_k[:,:c].copy_(k);expected_v[:,:c].copy_(v)
        pad_selected[(tr.cdiv(mx,128),m)](keys,scaled,used,outk,outv,n,mx,128,num_warps=4)
        if not torch.equal(outk,expected_k) or not torch.equal(outv.view(torch.int32),expected_v.view(torch.int32)):raise RuntimeError(f'conditional dispatch pad GPU preflight failed M={m} C={c}')
