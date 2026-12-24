"""Flat conditional graph: candidate proof unchanged; capacity-specific sampling.
All branches share a single dense native fallback buffer. No host predicate read
on the replay path. Empirical native shape qualification is still required.
"""
import torch
import torch.nn.functional as F
import triton as tr
import triton.language as tl
from lighthead.core.batch.path import BatchPath
from lighthead.core.metadata.path import ProgressiveSamplingPath
from lighthead.core.metadata.kernels import pack_union,pack_m1
from lighthead.bounds.screening.kernels import union_compact,fallback_flag
from lighthead.bounds.screening.sparse_union import compact as sparse_union,enabled as sparse_union_enabled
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
def account(Route,Used,Count,Routes,Selected,Fast,CandidateSum,CandidateMax,CAPS:tl.constexpr,ActualM=None,STRIDE:tl.constexpr=0,RescueCount=None):
    if ActualM is not None:
        # The capture is fixed, but the stats row is selected by the staged real M.
        offset=tl.load(ActualM)*STRIDE
        Routes=Routes+offset;Selected=Selected+offset;Fast=Fast+offset
        CandidateSum=CandidateSum+offset;CandidateMax=CandidateMax+offset
    r=tl.load(Route);c=tl.load(Used);n=tl.load(Count).to(tl.int64)
    tl.atomic_add(Routes+r,1,sem='relaxed')
    if RescueCount is not None:
        if r==5:tl.atomic_add(Routes+6,tl.load(RescueCount).to(tl.int64),sem='relaxed')
    # slot 0 = no sparse head selected; remaining slots correspond to caps.
    slot=tl.full((),0,tl.int32)
    for i in tl.static_range(len(CAPS)):
        slot=tl.where(c==CAPS[i],i+1,slot)
    tl.atomic_add(Selected+slot,1,sem='relaxed')
    if r==0:tl.atomic_add(Fast+slot,1,sem='relaxed')
    tl.atomic_add(CandidateSum,tl.maximum(n,0),sem='relaxed')
    tl.atomic_max(CandidateMax,tl.maximum(n,0),sem='relaxed')


class DynamicCapacityPath(ProgressiveSamplingPath):
    def __init__(self,head,x,caps,seed_count,policy,layout,p,temp,fp64=False,graph=True,enabled=None,padding=False,profile=False,compact_memory=False,skip_padding_rows=False,query_rescue=False,prune_bounds=False,direct_fused=False,direct_exact=False,direct_token=False,direct_rescue_caps=(),ordinary_timing=False,initial_token_diagnostic=False,initial_token_tile=None,skip_all_direct_sampler=None,initial_token_mid=None):
        self.policy=policy;self.layout=layout
        if enabled is not None and not set(enabled).issubset(caps):raise ValueError('unknown enabled capacity')
        self.active_caps=sorted(set(caps if enabled is None else enabled))
        if not self.active_caps:raise ValueError('no enabled capacity')
        self.direct_fused=bool(direct_fused)
        self.direct_token=bool(direct_token)
        import os
        self.skip_all_direct_sampler=self.direct_token and (os.getenv('LIGHTHEAD_DIRECT_SKIP_COMPACT_SAMPLER','0')=='1' if skip_all_direct_sampler is None else bool(skip_all_direct_sampler))
        self.direct_exact=bool(direct_exact or direct_token)
        self.direct_rescue_caps=tuple(direct_rescue_caps or (max(self.active_caps),))
        if (self.direct_rescue_caps!=tuple(sorted(set(self.direct_rescue_caps)))
                or self.direct_rescue_caps[-1]!=max(self.active_caps)
                or not set(self.direct_rescue_caps)<=set(caps)
                or (len(self.direct_rescue_caps)>1 and not self.direct_token)):
            raise ValueError('direct rescue requires sorted freshly qualified capacities ending at final cap')
        self.ordinary_timing=None
        if ordinary_timing and self.direct_exact:
            from lighthead.integration.vllm.ordinary_timing import OrdinaryGraphTiming
            self.ordinary_timing=OrdinaryGraphTiming(head_detail=True,
                fused_screen=getattr(head,'split_mode','split')!='split')
        if self.direct_exact and (self.direct_fused or len(self.active_caps)!=1 or policy!='qualified' or x.dtype!=torch.float16 or getattr(head,'softcap',None) is not None):
            raise ValueError('exact direct requires one qualified FP16 ordinary capacity without softcap')
        if self.direct_fused and (len(self.active_caps)!=1 or policy!='qualified' or x.dtype!=torch.float16):
            raise ValueError('TP1 direct fused requires a fixed-capacity qualified FP16 path')
        self.profile_timer=None
        if profile:
            if len(self.active_caps)!=1 or not graph:raise ValueError('TP1 profiling requires a fixed-capacity graph')
            from lighthead.integration.vllm.profiling import GraphProfile
            self.profile_timer=GraphProfile()
        self.capmax=max(self.active_caps);m=x.shape[0];n=head.n;dev=x.device
        self.legacy=True;self.head_only=False
        self.compact_memory=bool(compact_memory and len(self.active_caps)==1)
        scratch=getattr(head,'shared_workspace',None)
        dense=scratch is not None and bool(getattr(scratch,'dense',None)) and self.compact_memory
        filtered=scratch.dense_view('filtered',m,n) if dense else None
        logits=scratch.dense_view('logits',m,n) if dense else None
        self._keys={c:torch.full((m,c),n,device=dev,dtype=torch.int32) for c in self.active_caps}
        self._values={c:torch.full((m,c),-torch.inf,device=dev,dtype=x.dtype) for c in self.active_caps}
        self.samplers={c:BatchSampler(m,n,c,dev,head.sample_k,p,temp,fp64,dtype=x.dtype,filtered_buffer=filtered) for c in self.active_caps}
        self.sampler=self.samplers[self.capmax]
        self._materializers={c:s.materialize for c,s in self.samplers.items()}
        # Only capacity-dependent scaled buffers differ. The native sampler and
        # final output are common, including RNG state and temperature.
        for s in self.samplers.values():
            for name in ('mapping','seeds','pos','temperature','K','P','filtered','threshold','good','reason','force','token','route'):
                setattr(s,name,getattr(self.sampler,name))
        self.sampler.materialize=lambda keys:self._materializers[self.audit_capacity()](keys)
        self.enabled=torch.ones(len(self.active_caps),device=dev,dtype=torch.bool)
        self.init_stats(x,caps,padding)
        self.initial_certificate=None
        if initial_token_diagnostic:
            from .initial_certificate import make_initial_certificate
            self.initial_certificate=make_initial_certificate(self,head,x,seed_count,tile=initial_token_tile,mid=initial_token_mid)
        self.active_m=self.stats_m if skip_padding_rows and m>1 and len(self.active_caps)==1 else None
        self.sampler.actual_m=self.active_m
        self.prune_bounds=bool(prune_bounds and len(self.active_caps)==1)
        self.query_rescue=bool(query_rescue and self.compact_memory and m>=16)
        if self.query_rescue:self.sampler.enable_query_rescue(4,x.dtype)
        BatchPath.__init__(self,head,x,'union',caps,{c:m for c in self.active_caps},seed_count,graph,logits_buffer=logits,release_warm=self.compact_memory)
        self.reset_stats()

    def init_stats(self,x,caps,padding):
        self.stats_route_slots=14 if self.direct_token else 9 if self.direct_exact else 7
        self.stats_width=self.stats_route_slots+2*(len(caps)+1)+2
        self.stats_cap_slots=len(caps)+1
        m=x.shape[0]
        self.stats_m=torch.full((),m,device=x.device,dtype=torch.int32) if padding else None
        self.stats_buffer=torch.zeros((m+1 if padding else 1,self.stats_width),device=x.device,dtype=torch.int64)
        (self.route_counts,self.capacity_counts,self.capacity_fast_counts,
         self.candidate_sum,self.candidate_max)=self.stats_views(m)

    def stats_views(self,m):
        row=self.stats_buffer[m if self.stats_m is not None else 0]
        l=self.stats_cap_slots
        r=self.stats_route_slots
        return row[:r],row[r:r+l],row[r+l:r+2*l],row[-2:-1],row[-1:]

    def account_route(self,samp,uc):
        views=self.stats_views(0)
        account[(1,)](samp.route,self.used_capacity,uc,*views,tuple(self.native),
                      self.stats_m,self.stats_width,getattr(samp,'rescue_count',None),num_warps=1)

    def reset_stats(self):
        if getattr(self,"initial_certificate",None) is not None:self.initial_certificate.reset()
        self.stats_buffer.zero_()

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
        profile=self.profile_timer
        if profile:profile.mark('graph_start')
        timing=self.ordinary_timing
        if timing:timing.mark('start')
        softcap=getattr(h,'softcap',None)
        def full_linear(x,w):
            return F.linear(x,w)
        def stock_logits():
            logits=full_linear(x,h.w)
            if self.compact_memory:
                # Store raw stock logits for the existing forced-fallback and
                # full-head audits. This runs only on the dense route.
                self.y.copy_(logits)
                logits=self.y
            return softcap.transform(logits) if softcap is not None else logits
        # The original seed GEMM has its own independently qualified shape.
        # Final capacity may be smaller than M*seed_count when rows overlap.
        candidate_options={}
        if profile:candidate_options['profile']=profile
        if timing:candidate_options['head_events']=timing.head_events
        if self.active_m is not None:candidate_options['actual_m']=self.active_m
        if self.prune_bounds:candidate_options['prune_bounds']=True
        if self.direct_fused:candidate_options['seed_mode']='native'
        if self.initial_certificate is not None:candidate_options['initial_probe']=self.initial_certificate.initial
        if self.initial_certificate is not None and self.initial_certificate.mid_probe is not None:candidate_options['refinement_probe']=self.initial_certificate.after_first
        s=h.candidates(x,self.seed_cap,self.seed_count,**candidate_options)
        if timing:timing.mark('screen')
        self.state=s;bad=s['bad'].clone();self.bad=bad
        self.route.zero_();self.used_capacity.zero_();samp.route.zero_();samp.reason.fill_(3)
        if self.direct_exact:
            from .ordinary_direct import execute_exact_direct
            if profile:profile.mark('union_end')
            uc=execute_exact_direct(self,s,bad,if_body)
        elif self.direct_fused:
            from .direct_rescore import execute_direct
            if profile:profile.mark('union_end')
            uc=execute_direct(self,s,bad,if_body)
        else:
            ui=torch.empty(capmax,device=dev,dtype=torch.int32);uc=torch.zeros(1,device=dev,dtype=torch.int32)
            if m==1:pack_final[(tr.cdiv(capmax,128),)](s['seed'],s['terminal_lists'][0],s['terminal'],s['mask'],ui,uc,bad,n,self.seed_count,capmax,128,num_warps=4)
            elif sparse_union_enabled() and getattr(h,'sparse_initial_store',False):
                sparse_union(s,ui,uc,bad,n,m,capmax,self.active_m)
            else:union_compact[(tr.cdiv(n,256 if m<=16 else 64),)](s['mask'],ui,uc,bad,n,m,tr.next_power_of_2(m),capmax,256 if m<=16 else 64,ActualM=self.active_m,num_warps=4)
            self.packed_ids=ui;self.packed_count=uc
            flags=torch.empty(len(self.active_caps),device=dev,dtype=torch.bool)
            plan[(1,)](uc,s['ok'],self.force,bad,self.enabled,flags,n,tuple(self.active_caps),num_warps=1)
            # All GPU conditions are flat, not nested CUDA conditional graphs.
            if profile:profile.mark('union_end')
            for i,c in enumerate(self.active_caps):
                def head_branch(c=c):
                    keys=self._keys[c];valsout=self._values[c]
                    if m==1 and self.policy=='qualified':
                        vals=h.native_linear(x,self.gather(s['terminal_lists'][0],s['terminal'],c,bad))
                        pack_m1[(tr.cdiv(c,128),)](s['seed'],s['seed_values'],s['terminal_lists'][0],s['terminal'],vals,keys,valsout,bad,n,self.seed_count,c,c,128,num_warps=4)
                    else:
                        vals=h.native_linear(x,self.gather(ui,uc,c,bad))
                        if self.policy=='interval':native_rows[(c,m)](x,h.w,h.wn,s['hn'],ui,uc,s['mask'],vals,bad,bad,bad,n,self.d,c,h.acc,tr.next_power_of_2(self.d),False,True,ActualM=self.active_m,num_warps=4,enable_fp_fusion=False)
                        pack_union[(tr.cdiv(c,128),m)](ui,uc,vals,s['mask'],keys,valsout,bad,n,c,c,128,ActualM=self.active_m,num_warps=4)
                    self.route.fill_(1);self.used_capacity[0].fill_(c)
                    if len(self.active_caps)==1:return # use original one-cap sampler below
                    q=self.samplers[c];q.scaled.copy_(softcap.compact(valsout,keys,n) if softcap is not None else valsout)
                    if q.temp!=1.:apply_temperature(q.scaled,q.mapping,q.temperature)
                    b=tr.next_power_of_2(c)
                    # A pack failure never reaches the compact sampler as a valid head.
                    good=(bad[0]==0).reshape(())
                    certify_rows[(m,)](q.scaled,keys,good,q.force,q.threshold,q.good,q.reason,c,n,q.k,q.p,fp32(1.-q.p),b,num_warps=4,enable_fp_fusion=False)
                    sample_rows[(m,)](q.scaled,keys,q.threshold,q.good,q.mapping,q.seeds,q.pos,q.token,c,n,b,q.fp64,num_warps=4)
                if_body(flags[i],head_branch)
        if profile:profile.mark('rescore_end')
        def fallback():
            if not self.compact_memory:self.y.copy_(full_linear(x,h.w))
            self.route.zero_();self.used_capacity.zero_()
        flag=torch.empty((),device=dev,dtype=torch.bool);fallback_flag[(1,)](self.route,bad,flag,num_warps=1);if_body(flag,fallback)
        if profile:profile.mark('dense_head_end')
        if timing:timing.mark('head_fallback')
        head_good=self.route==1
        if len(self.active_caps)==1:
            c=self.active_caps[0]
            # Dense softcap is performed only inside the fallback branch.
            vals=self._values[c] if softcap is None else softcap.compact(self._values[c],self._keys[c],n)
            def project_query(rows):
                v=full_linear(rows,h.w)
                return softcap.transform(v) if softcap is not None else v
            query=(x,project_query) if self.query_rescue else None
            if softcap is None:
                samp.execute(self._keys[c],vals,head_good,self.y,stock_logits,if_body,profile=profile,compact_dense=self.compact_memory,query=query,skip_all_direct=self.skip_all_direct_sampler)
            else:
                samp.execute(self._keys[c],vals,head_good,self.y,stock_logits,if_body,transform_full=softcap.transform,profile=profile,compact_dense=self.compact_memory,query=query)
            samp.restore_direct_tokens()
            if self.initial_certificate is not None:self.initial_certificate.finish()
            if timing:timing.mark('sampler')
            if self.direct_token:
                from .ordinary_direct import account_token_routes
                account_token_routes(self)
            self.account_route(samp,uc)
            if timing:timing.mark('end')
            if profile:profile.mark('graph_end')
            return samp.token
        candidate=head_good&(samp.reason==1).any()&(samp.reason!=4).all()
        # Scatter only the active branch; one common full-width native filter.
        for i,c in enumerate(self.active_caps):
            def scatter(c=c):
                samp.filtered.fill_(-torch.inf)
                sk.scatter[(tr.cdiv(c,128),m)](self._keys[c],self.samplers[c].scaled,samp.filtered,n,c,128,num_warps=4)
            if_body(candidate&flags[i],scatter)
        def candidate_native():samp.native(samp.filtered,already_scaled=True);samp.route.fill_(1)
        if_body(candidate,candidate_native)
        for i,c in enumerate(self.active_caps):
            def tie(c=c):
                vs,perm=self.samplers[c].scaled.sort(dim=1);ids=self._keys[c].gather(1,perm).long();valid=(ids>=0)&(ids<n)
                kept=torch.isfinite(samp.filtered.gather(1,ids.clamp(0,n-1)))&valid
                split=((vs[:,1:]==vs[:,:-1])&torch.isfinite(vs[:,1:])&(kept[:,1:]!=kept[:,:-1])).any()
                samp.route.copy_(torch.where(split,2,1))
            if_body(candidate&flags[i],tie)
        def full_head():samp.native(softcap.transform(self.y) if softcap is not None else self.y);samp.route.fill_(3)
        def full_recompute():samp.native(stock_logits());samp.route.copy_(torch.where(samp.route==2,2,4))
        if_body(~head_good,full_head)
        if_body(head_good&((samp.reason==4).any()|(samp.route==2)),full_recompute)
        if self.initial_certificate is not None:self.initial_certificate.finish()
        self.account_route(samp,uc)
        return samp.token
