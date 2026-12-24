"""The joint quantization/FP16 top-k seed fitting and seed GEMM route, with directed bounds directed bounds.
No compact initial-capacity limit; no replacement of the old Humming layout.
"""
from types import SimpleNamespace
import torch
import torch.nn.functional as F
import triton as tr
from lighthead.data.channel_layout.plan import layout
from lighthead.core.variant.spec import parse_variant
from lighthead.data.captures.selection import select_seed
from lighthead.kernels.seed_gather.kernels import seed_gather
from lighthead.bounds.directed.head import norm
from lighthead.bounds.storage import candidate_buffers as allocate_candidate_buffers,sparse_initial_write_enabled
from lighthead.bounds.screening.sparse_mask import sparse_mask_enabled,sparse_validate_mask
from lighthead.bounds.screening.kernels import initial_emit,validate_mask,validate_meta,refine_emit
from lighthead.core.metadata.metadata import DirectedResidualMetadata
from lighthead.core.metadata.kernels import group_norm,seed_interval,refine_three

from lighthead.core.metadata.head import ProgressiveResidualHead

class NativeRescoreHead(ProgressiveResidualHead):
    def __init__(self,w,asset,variant,group=256,grid=9,iters=3,ctas=512,base_mode='humming',pipeline='optimized',warps=4,seed_tile=1024,initial_capacity=None,seed_backend='hierarchical',*,memory_guard=None):
        from lighthead.core.metadata.split_variant import parse_split_variant
        split=parse_split_variant(variant)
        if split is not None:
            high_bits,self.split_mode,self.split_tile=split
            if base_mode!='humming' or initial_capacity is not None:
                raise ValueError('split INT8 requires Native Humming and unbounded initial list')
            from lighthead.core.metadata.split_int8 import initialize_split
            initialize_split(self,w,asset,high_bits,group,ctas,warps,seed_backend,memory_guard=memory_guard)
        else:
            super().__init__(w,asset,variant,group,grid,iters,ctas,base_mode,pipeline,warps,seed_tile,initial_capacity,seed_backend,memory_guard=memory_guard)

    def coarse_and_norm(self,x,approximate_logits,*,rowwise=False,profile=None,head_events=None):
        """Shared fixed/dynamic prologue. The serial path retains its order."""
        m,d=x.shape;n=self.n;dev=x.device
        def coarse():
            hp=x.index_select(1,self.perm).contiguous()
            y=self.project_coarse(hp) if approximate_logits is None else approximate_logits
            if y.dtype!=x.dtype or y.ndim!=2 or y.shape[0]!=m or y.shape[1]<n:
                raise ValueError('Humming output contract')
            return hp,y[:,:n].contiguous()
        def groups(an,bad):
            group_norm[(self.ng,m)](x,self.inv_diag,self.group_ids,an,bad,
                d,self.ng,self.group_width,tr.next_power_of_2(self.group_width),rowwise,
                num_warps=4,enable_fp_fusion=False)
        if head_events is not None:head_events[0].record()
        hp,y=coarse()
        if profile:profile.mark('coarse_end')
        if head_events is not None:head_events[1].record()
        hn=norm(x);bad=torch.zeros(m if rowwise else 1,device=dev,dtype=torch.int32)
        an=torch.empty((m,self.ng),device=dev,dtype=torch.float32)
        groups(an,bad)
        return hp,y,hn,an,bad

    def configure_initial_norms(self,serving):
        """Precompute immutable quantized norm metadata only for live serving."""
        import os
        self.sparse_initial_store=bool(serving)
        self.norm_int8_metadata=None
        self.norm_int8_recheck=os.getenv('LIGHTHEAD_NORM_RECHECK','1')!='0'
        if (sparse_initial_write_enabled(sparse_mask_enabled(),serving)
                and os.getenv('LIGHTHEAD_NORM_INT8','1')!='0'
                and getattr(self,'split_mode','split')=='split'
                and self.ng<=1024 and torch.cuda.get_device_capability(self.w.device)>=(7,5)):
            from lighthead.bounds.screening.norm_int8 import quantize_norms
            q,s=quantize_norms(self.r0)
            # Real metadata is nonnegative and finite. Fail closed to the
            # original path if the quantization geometry is not usable.
            if bool((s>0).all().item()):self.norm_int8_metadata=(q,s)

    def norm_int8_active(self,m,sparse_store):
        return bool(sparse_store and m>=16 and getattr(self,'norm_int8_metadata',None) is not None)

    def emit_initial_norm_int8(self,y,hn,an,zl,zh,lo,hi,sm,t,src,ct,bad,mask,
                                seed,dst,*,rowwise,direct_int8,actual_m,pad_lo=False):
        from lighthead.bounds.screening.norm_int8 import emit_norm_int8,restore_norm_bounds
        rq,rs=self.norm_int8_metadata
        recheck=self.norm_int8_recheck
        # Reuse the already allocated refinement ping-pong list. Only an
        # M-element temporary counter is needed, never a new M*N buffer.
        coarse_ids=dst if recheck else src
        coarse_count=torch.zeros_like(ct) if recheck else ct
        emit_norm_int8(y,self.qn,self.wn,hn,an,rq,rs,zl,zh,lo,hi,sm,t,coarse_ids,coarse_count,bad,mask,self.acc,
                       rowwise=rowwise,store_center=not direct_int8,actual_m=actual_m,pad_lo=pad_lo,write_bounds=not recheck)
        if recheck:
            restore_norm_bounds(y,self.qn,self.wn,self.r0,an,hn,zl,zh,lo,hi,t,seed,
                coarse_ids,coarse_count,src,ct,bad,self.acc,rowwise=rowwise,
                store_center=not direct_int8,actual_m=actual_m)

    def bind_native(self,backend):
        if not hasattr(self,'_native_by_m'):self._native_by_m={}
        if backend.m in self._native_by_m:raise RuntimeError('duplicate native plan')
        self._native_by_m[backend.m]=backend

    def native_linear(self,x,w):
        return self._native_by_m[x.shape[0]].linear(x,w)

    def dense_mask(self,name,m,n,dev,clear=False):
        scratch=getattr(self,'shared_workspace',None)
        view=scratch.dense_view(name,m,n) if scratch is not None and getattr(scratch,'dense',None) else None
        if view is None:
            return torch.zeros((m,n),device=dev,dtype=torch.bool) if clear else torch.empty((m,n),device=dev,dtype=torch.bool)
        if clear:view.zero_()
        return view

    def candidate_buffers(self,m,n,dev):
        workspace=getattr(self,'shared_workspace',None)
        if workspace is not None:return workspace.candidate_buffers(m,n)
        return allocate_candidate_buffers(m,n,dev,self.w.dtype)

    def seed_weights(self,capacity,d,x):
        workspace=getattr(self,'shared_workspace',None)
        return workspace.gather(capacity,d) if workspace is not None else torch.empty((capacity,d),device=x.device,dtype=x.dtype)

    def approximate(self,x):
        """Native INT5 projection in the shard-specific channel order."""
        return self.layers[0](self.coarse_input(x))[:,:self.n].contiguous()

    def _fused_candidates(self,x,hp,y,hn,an,seed,sv,sl,su,t,sm,bad,domain_bad,seed_count,snapshots,*,runtime_k=None,max_k=None,if_body=None,rowwise=False,prune_bounds=False,profile=None,actual_m=None,head_events=None):
        """Shared fixed/dynamic single-launch screening and low-digit refinement.

        The large-k branch retains the existing full initial-order-statistic
        algorithm, since the seed threshold cannot certify k>seed_count.
        A single optional large-k node overwrites the fused output in place.
        """
        from lighthead.bounds.screening.split_int8 import fused_split_int8,refine_split_int8
        m,d=x.shape;n=self.n;dev=x.device
        db=tr.next_power_of_2(d);gb=tr.next_power_of_2(self.ng)
        zl,zh,lo,hi,src,dst=self.candidate_buffers(m,n,dev)
        initial=torch.zeros(m,device=dev,dtype=torch.int32)
        terminal=torch.zeros_like(initial)
        mask=self.dense_mask('mask',m,n,dev)
        sparse=sparse_mask_enabled(snapshots)
        sparse_store=sparse_initial_write_enabled(sparse,getattr(self,'sparse_initial_store',False))
        ml=torch.empty_like(lo) if snapshots else bad
        mu=torch.empty_like(hi) if snapshots else bad
        p,s,r,_,b,_mul=self.planes[0]
        tile=self.split_tile;persistent=self.split_mode=='persistent'
        tiles=tr.cdiv(n,tile)
        work=torch.zeros_like(initial) if persistent else initial
        def fused():
            fused_split_int8[(min(self.ctas,tiles) if persistent else tiles,m)](
                y,self.qn,self.wn,self.r0,an,hn,hp,p,s,r,zl,zh,lo,hi,sm,t,
                initial,dst,terminal,bad,mask,ml,mu,n,d,self.g,self.ng,b,self.acc,
                db,gb,tile,rowwise,prune_bounds,snapshots,work,persistent,ActualM=actual_m,SEED_MASK_ONLY=sparse,SPARSE_STORE=sparse_store,
                num_warps=self.warps,enable_fp_fusion=False)
        if runtime_k is None:
            fused()
        else:
            if if_body is None or not seed_count<=max_k<=n:
                raise ValueError('dynamic candidate geometry')
            from lighthead.bounds.screening.kernels import reemit_large
            from lighthead.sampling.policy import lower_cutoff
            large=(runtime_k>seed_count).any()
            def large_k():
                # Initial seed interval uses +inf for k>S. Compute every initial
                # bound, then safely derive the kth lower endpoint over N.
                initial.zero_();terminal.zero_()
                initial_emit[(tr.cdiv(n,64),m)](
                    y,self.qn,self.wn,self.r0,an,hn,zl,zh,lo,hi,sm,t,src,initial,bad,
                    n,self.ng,gb,self.acc,64,False,rowwise,mask,False,ActualM=actual_m,PAD_LO=True,SEED_MASK_ONLY=sparse,
                    num_warps=4,enable_fp_fusion=False)
                is_large=runtime_k>seed_count
                kth=lower_cutoff(lo,runtime_k,max_k)
                if getattr(self,'softcap',None) is not None:kth=self.softcap.widen(kth)
                t.copy_(torch.where(is_large,kth,t))
                bad.bitwise_or_(((runtime_k<1)|(runtime_k>max_k)).any().to(bad.dtype))
                initial.copy_(torch.where(is_large,0,initial))
                reemit_large[(tr.cdiv(n,256),m)](hi,sm,t,runtime_k,src,initial,bad,n,seed_count,256,ActualM=actual_m,num_warps=4)
                if snapshots:
                    ml.copy_(lo);mu.copy_(hi)
                refine_split_int8[(self.ctas,m)](
                    hp,an,hn,src,initial,p,s,r,self.wn,zl,zh,lo,hi,t,dst,terminal,bad,
                    n,d,self.g,self.ng,b,self.acc,db,gb,self.ctas,rowwise,ActualM=actual_m,
                    num_warps=self.warps,enable_fp_fusion=False)
            # Ordinary small-k replay pays only for the fused kernel and
            # the existing conditional predicate. For k>S the seed threshold
            # is +inf, so fused skips valid nonseeds in those rows. The large
            # branch then overwrites *all* bounds, counts and final lists.
            fused()
            if_body(large,large_k)
        if profile:profile.mark('refinement_end')
        if head_events is not None:head_events[4].record()
        if sparse:
            counts=sparse_validate_mask(lo,hi,sm,t,mask,dst,terminal,bad,seed_count,
                                        rowwise=rowwise,actual_m=actual_m)
        else:
            counts=torch.zeros_like(terminal)
            validate_mask[(tr.cdiv(n,512),m)](lo,hi,sm,t,mask,counts,bad,n,512,rowwise,prune_bounds,ActualM=actual_m,num_warps=4)
        validate_meta[(m,)](x,sl,su,t,initial,terminal,counts,bad,n,d,seed_count,db,tr.next_power_of_2(max(2,seed_count)),rowwise,ActualM=actual_m,num_warps=4)
        if profile:profile.mark('validate_end')
        if head_events is not None:head_events[5].record()
        stages=[(ml,mu,initial),(lo.clone(),hi.clone(),terminal.clone())] if snapshots else []
        return dict(mask=mask,lower=lo,upper=hi,seed=seed,seed_values=sv,seed_mask=sm,seed_lower=sl,seed_upper=su,threshold=t,initial=initial,terminal=terminal,terminal_lists=list(dst.unbind(0)),terminal_ids=dst,ok=(bad==0 if rowwise else bad[0]==0),counts=counts,hn=hn,stages=stages,bad=bad,domain_bad=domain_bad)

    def candidates(self,x,seed_capacity,seed_count,snapshots=False,approximate_logits=None,*,profile=None,actual_m=None,prune_bounds=False,seed_mode=None,head_events=None,initial_probe=None,refinement_probe=None):
        if head_events is not None and len(head_events)!=6:raise ValueError('head timing requires six events')
        if prune_bounds and snapshots:raise ValueError('pruned bounds cannot be audited as dense intervals')
        m,d=x.shape;n=self.n;dev=x.device
        if x.dtype!=self.w.dtype or not x.is_contiguous() or d!=self.d:raise ValueError('contiguous native 16-bit head input only')
        if not 1<=self.sample_k<=seed_count<=min(n,256) or seed_capacity<m*seed_count:raise ValueError('seed geometry')
        domain_bad=None
        if x.dtype==torch.bfloat16:
            from lighthead.bounds.bf16 import sanitize
            x,domain_bad=sanitize(x)
        gb=tr.next_power_of_2(self.ng);db=tr.next_power_of_2(d)
        hp,y,hn,an,bad=self.coarse_and_norm(x,approximate_logits,
            profile=profile,head_events=head_events)
        # Restore the hierarchical seed selector for M1 and FP16 top-k seed FP16 topk for M>1.
        seed=(select_seed(y.flatten().float(),seed_count,'hierarchical')[None,:] if m==1 and self.seed_backend=='hierarchical' else y.topk(seed_count,dim=1).indices).contiguous()
        if profile:profile.mark('seed_prepare_end')
        from .seed_policy import resolve_seed_mode
        seed_mode=resolve_seed_mode(getattr(self,'performance_seed_mode','native') if seed_mode is None else seed_mode,m,snapshots=snapshots)
        sv=torch.empty((m,seed_count),device=dev,dtype=torch.float32);sl=torch.empty_like(sv);su=torch.empty_like(sv)
        t=torch.empty(m,device=dev,dtype=torch.float32);sm=self.dense_mask('seed_mask',m,n,dev,clear=True)
        if seed_mode=='directed':
            from .seed_rescore import directed_seed_bounds
            directed_seed_bounds(x,self.w,seed,hn,self.wn,sv,sl,su,t,sm,bad,self.sample_k,self.acc)
            if profile:
                profile.mark('seed_gather_end');profile.mark('seed_gemm_end')
        else:
            sw=self.seed_weights(seed_capacity,d,x)
            seed_gather[(seed_capacity,)](self.w,seed,sw,n,d,m*seed_count,db,num_warps=4)
            if profile:profile.mark('seed_gather_end')
            values=self.native_linear(x,sw)
            if profile:profile.mark('seed_gemm_end')
            seed_interval[(m,)](values,seed,hn,self.wn,sv,sl,su,t,sm,bad,n,seed_count,seed_capacity,self.sample_k,self.acc,tr.next_power_of_2(max(2,seed_count)),num_warps=4,enable_fp_fusion=False)
        if domain_bad is not None:bad.bitwise_or_(domain_bad.to(bad.dtype))
        if getattr(self,'softcap',None) is not None:
            t.copy_(self.softcap.widen(t))
        if profile:profile.mark('threshold_end')
        if head_events is not None:head_events[2].record()
        if getattr(self,'split_mode','split')!='split':
            return self._fused_candidates(x,hp,y,hn,an,seed,sv,sl,su,t,sm,bad,domain_bad,seed_count,snapshots,prune_bounds=prune_bounds,profile=profile,actual_m=actual_m,head_events=head_events)
        zl,zh,lo,hi,src,dst=self.candidate_buffers(m,n,dev)
        direct_int8=getattr(self,'split_bits',None)==(8,0)
        ct=torch.zeros(m,device=dev,dtype=torch.int32);nc=ct if direct_int8 else torch.zeros_like(ct)
        sparse=sparse_mask_enabled(snapshots)
        sparse_store=sparse_initial_write_enabled(sparse,getattr(self,'sparse_initial_store',False))
        mask=self.dense_mask('mask',m,n,dev) if prune_bounds or sparse else None
        if self.norm_int8_active(m,sparse_store):
            self.emit_initial_norm_int8(y,hn,an,zl,zh,lo,hi,sm,t,src,ct,bad,mask,seed,dst,
                                       rowwise=False,direct_int8=direct_int8,actual_m=actual_m)
        else:
            initial_emit[(tr.cdiv(n,64),m)](y,self.qn,self.wn,self.r0,an,hn,zl,zh,lo,hi,sm,t,src,ct,bad,n,self.ng,gb,self.acc,64,False,False,mask,prune_bounds,STORE_CENTER=not direct_int8,ActualM=actual_m,SEED_MASK_ONLY=sparse,SPARSE_STORE=sparse_store,num_warps=4,enable_fp_fusion=False)
        early=None
        balance_state=None
        if initial_probe is not None:
            early=initial_probe(x,seed,sl,su,t,sm,src,ct,lo,hi,bad,False)
        initial=ct if direct_int8 and early is None else ct.clone();stages=[]
        if early is not None:
            if not sparse or snapshots:raise ValueError('early token exit requires ordinary sparse mask without snapshots')
            # The early proof covers the complete initial support; only
            # unresolved rows need residual refinement and a logit packet.
            # The seed-only mask still satisfies the terminal count contract.
            ct.masked_fill_(early[0],0)
        if profile:profile.mark('initial_end')
        if head_events is not None:head_events[3].record()
        if snapshots:stages.append((lo.clone(),hi.clone(),ct.clone()))
        if getattr(self,'split_bits',None)==(8,0):
            # Certified full INT8 screening is already the terminal list.
            # Retain seed intervals, mask/list validation and qualified FP16 rescore.
            pass
        elif getattr(self,'split_bits',None) is not None:
            from lighthead.bounds.screening.split_int8 import refine_split_int8
            p,s,r,_,b,_mul=self.planes[0]
            refine_split_int8[(self.ctas,m)](hp,an,hn,src,ct,p,s,r,self.wn,zl,zh,lo,hi,t,dst,nc,bad,n,d,self.g,self.ng,b,self.acc,db,gb,self.ctas,ActualM=actual_m,SKIP_EMPTY=early is not None,num_warps=self.warps,enable_fp_fusion=False)
            src,ct=dst,nc
            if snapshots:stages.append((lo.clone(),hi.clone(),ct.clone()))
        elif refinement_probe is not None:
            if early is None or not sparse or snapshots or len(self.planes)<2:
                raise ValueError('middle token proof requires ordinary initial early exit and multi-plane screening')
            p,s,r,_,b,_mul=self.planes[0]
            nc.zero_()
            refine_emit[(self.ctas,m)](hp,an,hn,src,ct,p,s,r,self.wn,zl,zh,lo,hi,t,dst,nc,bad,n,d,self.g,self.ng,b,self.acc,db,gb,self.ctas,False,ActualM=actual_m,SKIP_EMPTY=True,num_warps=self.warps,enable_fp_fusion=False)
            src,dst=dst,src;ct,nc=nc,ct
            early=refinement_probe(x,seed,sl,su,t,sm,src,ct,lo,hi,bad,False,early)
            ct.masked_fill_(early[0],0)
            planes=self.planes[1:]
            # No changes to the residual kernels or their arithmetic. Only
            # the proof-enabled path splits off the first residual stage.
            if self.pipeline=='split' or len(planes)==1:
                for p,s,r,_,b,_mul in planes:
                    nc.zero_()
                    refine_emit[(self.ctas,m)](hp,an,hn,src,ct,p,s,r,self.wn,zl,zh,lo,hi,t,dst,nc,bad,n,d,self.g,self.ng,b,self.acc,db,gb,self.ctas,False,ActualM=actual_m,SKIP_EMPTY=True,num_warps=self.warps,enable_fp_fusion=False)
                    src,dst=dst,src;ct,nc=nc,ct
            else:
                ps=[p[:3] for p in planes];np=len(ps);ps+=ps[-1:]*(3-np)
                nc.zero_()
                from lighthead.bounds.screening.refine_balance_policy import balance_config
                balance=balance_config(m,n) if getattr(self,"refine_balance_enabled",True) else None
                if balance is not None and np in (2,3):
                    from lighthead.bounds.screening.refine_balance import launch_balanced
                    balance_state=launch_balanced(self,hp,an,hn,src,ct,planes,zl,zh,lo,hi,t,dst,nc,bad,
                        actual_m=actual_m,config=balance)
                else:
                    refine_three[(self.ctas,m)](hp,an,hn,src,ct,*[z for p in ps for z in p],self.wn,zl,zh,lo,hi,t,dst,nc,bad,bad,bad,bad,bad,bad,bad,bad,bad,n,d,self.g,self.ng,self.acc,db,gb,self.ctas,False,np,False,False,ActualM=actual_m,SKIP_EMPTY=True,num_warps=self.warps,enable_fp_fusion=False)
                src,ct=dst,nc
        elif self.pipeline=='split':
            for p,s,r,_,b,_mul in self.planes:
                nc.zero_()
                refine_emit[(self.ctas,m)](hp,an,hn,src,ct,p,s,r,self.wn,zl,zh,lo,hi,t,dst,nc,bad,n,d,self.g,self.ng,b,self.acc,db,gb,self.ctas,ActualM=actual_m,SKIP_EMPTY=early is not None,num_warps=self.warps,enable_fp_fusion=False)
                src,dst=dst,src;ct,nc=nc,ct
                if snapshots:stages.append((lo.clone(),hi.clone(),ct.clone()))
        else:
            ps=[p[:3] for p in self.planes];np=len(ps);ps+=ps[-1:]*(3-np)
            if snapshots:
                ml=lo.clone();mu=hi.clone();mi=torch.empty_like(src);mc=torch.zeros_like(ct)
                ml2=lo.clone();mu2=hi.clone();mi2=torch.empty_like(src);mc2=torch.zeros_like(ct)
            else:ml=mu=mi=mc=ml2=mu2=mi2=mc2=bad
            from lighthead.bounds.screening.refine_balance_policy import balance_config
            balance=balance_config(m,n,snapshots=snapshots) if getattr(self,"refine_balance_enabled",True) else None
            if balance is not None and np in (2,3):
                from lighthead.bounds.screening.refine_balance import launch_balanced
                balance_state=launch_balanced(self,hp,an,hn,src,ct,self.planes,zl,zh,lo,hi,t,dst,nc,bad,
                    actual_m=actual_m,config=balance)
            else:
                refine_three[(self.ctas,m)](hp,an,hn,src,ct,*[z for p in ps for z in p],self.wn,zl,zh,lo,hi,t,dst,nc,ml,mu,mi,mc,ml2,mu2,mi2,mc2,bad,n,d,self.g,self.ng,self.acc,db,gb,self.ctas,snapshots,np,ActualM=actual_m,SKIP_EMPTY=early is not None,num_warps=self.warps,enable_fp_fusion=False)
            if snapshots:
                stages.append((ml,mu,mc))
                if np==3:stages.append((ml2,mu2,mc2))
            src,ct=dst,nc
            if snapshots:stages.append((lo.clone(),hi.clone(),ct.clone()))
        if profile:profile.mark('refinement_end')
        if head_events is not None:head_events[4].record()
        if mask is None:mask=self.dense_mask('mask',m,n,dev)
        if sparse:
            counts=sparse_validate_mask(lo,hi,sm,t,mask,src,ct,bad,seed_count,actual_m=actual_m)
        else:
            counts=torch.zeros_like(ct)
            validate_mask[(tr.cdiv(n,512),m)](lo,hi,sm,t,mask,counts,bad,n,512,False,prune_bounds,ActualM=actual_m,num_warps=4)
        validate_meta[(m,)](x,sl,su,t,initial,ct,counts,bad,n,d,seed_count,db,tr.next_power_of_2(max(2,seed_count)),ActualM=actual_m,num_warps=4)
        if profile:profile.mark('validate_end')
        if head_events is not None:head_events[5].record()
        result=dict(early_tokens=early,refine_balance=balance_state,mask=mask,lower=lo,upper=hi,seed=seed,seed_values=sv,seed_mask=sm,seed_lower=sl,seed_upper=su,threshold=t,initial=initial,terminal=ct,terminal_lists=list(src.unbind(0)),terminal_ids=src,ok=bad[0]==0,hn=hn,stages=stages,bad=bad,domain_bad=domain_bad)
        if profile:result['counts']=counts
        return result

    def candidates_dynamic(self,x,seed_capacity,seed_count,snapshots=False,approximate_logits=None,*,runtime_k=None,max_k=None,if_body=None,rowwise=False,prune_bounds=False,seed_rows=None,seed_mode=None,seed_events=None,head_events=None,threshold_reduce=None,profile_counts=False,actual_m=None,initial_probe=None,refinement_probe=None):
        m,d=x.shape;n=self.n;dev=x.device
        if x.dtype!=self.w.dtype or not x.is_contiguous() or d!=self.d:raise ValueError('contiguous native 16-bit head input only')
        rows_per_seed_gemm=m if seed_rows is None else seed_rows
        if (not 1<=self.sample_k<=seed_count<=min(n,256)
                or not 1<=rows_per_seed_gemm<=m or seed_capacity<rows_per_seed_gemm*seed_count):
            raise ValueError('seed geometry')
        from .seed_policy import resolve_seed_mode
        seed_mode=resolve_seed_mode(getattr(self,'performance_seed_mode','native') if seed_mode is None else seed_mode,m,snapshots=snapshots,seed_rows=seed_rows)
        if seed_mode in ('rowwise','rowwise_splitk') and (not rowwise or seed_rows is not None or x.dtype!=torch.float16):
            raise ValueError('experimental point seed mode requires rowwise FP16 screening without split seed GEMM')
        if seed_events is not None and (len(seed_events)!=3 or seed_rows is not None):
            raise ValueError('seed timing requires three events and unsplit seed geometry')
        if rowwise and runtime_k is not None and max_k != seed_count:raise ValueError("rowwise screening requires K within the seed set")
        if prune_bounds and (runtime_k is not None or snapshots):raise ValueError("pruned bounds require a fixed cutoff and no snapshots")
        if (threshold_reduce is not None or profile_counts) and (not rowwise or snapshots or getattr(self,'split_bits',None) is not None):
            raise ValueError('TP2 stage diagnostics/threshold require rowwise progressive screening')
        if head_events is not None and len(head_events)!=6:raise ValueError('head timing requires six events')
        if profile_counts and len(self.planes)!=3:raise ValueError('stage counters require three refinement planes')
        domain_bad=None
        if x.dtype==torch.bfloat16:
            from lighthead.bounds.bf16 import sanitize
            if rowwise:
                from lighthead.bounds.bf16 import domain_mask
                domain_bad=(~domain_mask(x)).any(dim=1)
                x=torch.where(domain_bad[:,None],0,x)
            else:
                x,domain_bad=sanitize(x)
        gb=tr.next_power_of_2(self.ng);db=tr.next_power_of_2(d)
        hp,y,hn,an,bad=self.coarse_and_norm(x,approximate_logits,
            rowwise=rowwise,head_events=head_events)
        # Restore the hierarchical seed selector for M1 and FP16 top-k seed FP16 topk for M>1.
        seed=(select_seed(y.flatten().float(),seed_count,'hierarchical')[None,:] if m==1 and self.seed_backend=='hierarchical' else y.topk(seed_count,dim=1).indices).contiguous()
        sv=torch.empty((m,seed_count),device=dev,dtype=torch.float32);sl=torch.empty_like(sv);su=torch.empty_like(sv)
        t=torch.empty(m,device=dev,dtype=torch.float32);sm=self.dense_mask('seed_mask',m,n,dev,clear=True)
        if seed_events is not None:seed_events[0].record()
        if seed_mode=='native':
            sw=self.seed_weights(seed_capacity,d,x)
            for start in range(0,m,rows_per_seed_gemm):
                stop=min(start+rows_per_seed_gemm,m)
                seed_gather[(seed_capacity,)](self.w,seed[start:stop],sw,n,d,(stop-start)*seed_count,db,num_warps=4)
                # Preserve the original M and its qualified descriptor. Split
                # only the weight columns used by each subset of seed rows.
                values=self.native_linear(x,sw)
                if seed_events is not None:seed_events[1].record()
                seed_interval[(stop-start,)](
                    values,seed,hn,self.wn,sv,sl,su,t,sm,bad,n,seed_count,seed_capacity,
                    self.sample_k,self.acc,tr.next_power_of_2(max(2,seed_count)),
                    runtime_k if runtime_k is not None else seed,runtime_k is not None,
                    rowwise,start,num_warps=4,enable_fp_fusion=False,
                )
        elif seed_mode=='directed':
            from .seed_rescore import directed_seed_bounds
            directed_seed_bounds(x,self.w,seed,hn,self.wn,sv,sl,su,t,sm,bad,self.sample_k,self.acc,runtime_k=runtime_k,rowwise=rowwise)
            if seed_events is not None:seed_events[1].record()
        else:
            from .seed_rescore import seed_rescore
            values,layout,parts=seed_rescore(x,self.w,seed,seed_mode)
            if seed_events is not None:seed_events[1].record()
            # No gathered W buffer or cross-query output. The split-K
            # reduction and single FP16 rounding happen in seed_interval.
            seed_interval[(m,)](
                values,seed,hn,self.wn,sv,sl,su,t,sm,bad,n,seed_count,seed_count,
                self.sample_k,self.acc,tr.next_power_of_2(max(2,seed_count)),
                runtime_k if runtime_k is not None else seed,runtime_k is not None,
                True,0,layout,parts,num_warps=4,enable_fp_fusion=False,
            )
        if seed_events is not None:seed_events[2].record()
        if domain_bad is not None:bad.bitwise_or_(domain_bad.to(bad.dtype))
        if getattr(self,'softcap',None) is not None:
            # Widen the raw seed cutoff before sharing it. max of safe local
            # lower bounds remains a safe lower bound for the global cutoff.
            t.copy_(self.softcap.widen(t))
        if threshold_reduce is not None:threshold_reduce(t,bad)
        if head_events is not None:head_events[2].record()
        if getattr(self,'split_mode','split')!='split':
            return self._fused_candidates(x,hp,y,hn,an,seed,sv,sl,su,t,sm,bad,domain_bad,seed_count,snapshots,runtime_k=runtime_k,max_k=max_k,if_body=if_body,rowwise=rowwise,prune_bounds=prune_bounds,actual_m=actual_m,head_events=head_events)
        zl,zh,lo,hi,src,dst=self.candidate_buffers(m,n,dev)
        direct_int8=getattr(self,'split_bits',None)==(8,0)
        ct=torch.zeros(m,device=dev,dtype=torch.int32);nc=ct if direct_int8 else torch.zeros_like(ct)
        mask=self.dense_mask('mask',m,n,dev)
        sparse=sparse_mask_enabled(snapshots)
        sparse_store=sparse_initial_write_enabled(sparse,getattr(self,'sparse_initial_store',False))
        # Only the non-rowwise dynamic path can lower its initial cutoff
        # through the full-vocabulary order statistic. Reuse its existing
        # GPU predicate to retain the dense initial stores on those replays.
        large_k_needed=(runtime_k>seed_count).any() if runtime_k is not None and not rowwise else None
        def original_initial():
            initial_emit[(tr.cdiv(n,64),m)](y,self.qn,self.wn,self.r0,an,hn,zl,zh,lo,hi,sm,t,src,ct,bad,n,self.ng,gb,self.acc,64,False,rowwise,mask,prune_bounds,STORE_CENTER=not direct_int8,ActualM=actual_m,PAD_LO=runtime_k is not None,SEED_MASK_ONLY=sparse,SPARSE_STORE=sparse_store,FullStore=large_k_needed if sparse_store else None,num_warps=4,enable_fp_fusion=False)
        if self.norm_int8_active(m,sparse_store):
            def integer_initial():
                self.emit_initial_norm_int8(y,hn,an,zl,zh,lo,hi,sm,t,src,ct,bad,mask,seed,dst,
                    rowwise=rowwise,direct_int8=direct_int8,actual_m=actual_m,pad_lo=runtime_k is not None)
            if large_k_needed is None:
                integer_initial()
            else:
                # Large-K re-emission consumes complete, original bounds.
                # Both conditional bodies can execute during eager warmup.
                if_body(~large_k_needed,integer_initial)
                def dense_initial():
                    ct.zero_()
                    original_initial()
                if_body(large_k_needed,dense_initial)
        else:
            original_initial()
        if runtime_k is not None and not rowwise:
            if if_body is None or not seed_count<=max_k<=n:raise ValueError('dynamic candidate geometry')
            from lighthead.bounds.screening.kernels import reemit_large
            def large_k():
                # kth lower endpoint across all N <= kth true FP16 logit.
                # Re-use initial intervals, never estimate the cutoff from an
                # approximate top-k alone. All ties survive the >= comparison.
                large=runtime_k>seed_count
                from lighthead.sampling.policy import lower_cutoff
                kth=lower_cutoff(lo,runtime_k,max_k)
                if getattr(self,'softcap',None) is not None:kth=self.softcap.widen(kth)
                t.copy_(torch.where(large,kth,t))
                bad.bitwise_or_(((runtime_k<1)|(runtime_k>max_k)).any().to(bad.dtype))
                ct.copy_(torch.where(large,0,ct))
                reemit_large[(tr.cdiv(n,256),m)](hi,sm,t,runtime_k,src,ct,bad,n,seed_count,256,ActualM=actual_m,num_warps=4)
            if_body(large_k_needed,large_k)
        early=None
        balance_state=None
        if initial_probe is not None:
            early=initial_probe(x,seed,sl,su,t,sm,src,ct,lo,hi,bad,rowwise)
        initial=ct if direct_int8 and early is None else ct.clone();stages=[];stage_counts=[]
        if early is not None:
            if not sparse or snapshots or rowwise:raise ValueError('early token exit requires ordinary sparse mask without snapshots')
            # The early proof covers the complete initial support; only
            # unresolved rows need residual refinement and a logit packet.
            # The seed-only mask still satisfies the terminal count contract.
            ct.masked_fill_(early[0],0)
        if head_events is not None:head_events[3].record()
        if snapshots:stages.append((lo.clone(),hi.clone(),ct.clone()))
        if getattr(self,'split_bits',None)==(8,0):
            # Certified full INT8 screening is already the terminal list.
            # Retain seed intervals, mask/list validation and qualified FP16 rescore.
            pass
        elif getattr(self,'split_bits',None) is not None:
            from lighthead.bounds.screening.split_int8 import refine_split_int8
            p,s,r,_,b,_mul=self.planes[0]
            refine_split_int8[(self.ctas,m)](hp,an,hn,src,ct,p,s,r,self.wn,zl,zh,lo,hi,t,dst,nc,bad,n,d,self.g,self.ng,b,self.acc,db,gb,self.ctas,rowwise,ActualM=actual_m,SKIP_EMPTY=early is not None,num_warps=self.warps,enable_fp_fusion=False)
            src,ct=dst,nc
            if snapshots:stages.append((lo.clone(),hi.clone(),ct.clone()))
        elif refinement_probe is not None:
            if early is None or not sparse or snapshots or len(self.planes)<2:
                raise ValueError('middle token proof requires ordinary initial early exit and multi-plane screening')
            p,s,r,_,b,_mul=self.planes[0]
            nc.zero_()
            refine_emit[(self.ctas,m)](hp,an,hn,src,ct,p,s,r,self.wn,zl,zh,lo,hi,t,dst,nc,bad,n,d,self.g,self.ng,b,self.acc,db,gb,self.ctas,rowwise,ActualM=actual_m,SKIP_EMPTY=True,num_warps=self.warps,enable_fp_fusion=False)
            src,dst=dst,src;ct,nc=nc,ct
            early=refinement_probe(x,seed,sl,su,t,sm,src,ct,lo,hi,bad,rowwise,early)
            ct.masked_fill_(early[0],0)
            planes=self.planes[1:]
            # No changes to the residual kernels or their arithmetic. Only
            # the proof-enabled path splits off the first residual stage.
            if self.pipeline=='split' or len(planes)==1:
                for p,s,r,_,b,_mul in planes:
                    nc.zero_()
                    refine_emit[(self.ctas,m)](hp,an,hn,src,ct,p,s,r,self.wn,zl,zh,lo,hi,t,dst,nc,bad,n,d,self.g,self.ng,b,self.acc,db,gb,self.ctas,rowwise,ActualM=actual_m,SKIP_EMPTY=True,num_warps=self.warps,enable_fp_fusion=False)
                    src,dst=dst,src;ct,nc=nc,ct
            else:
                ps=[p[:3] for p in planes];np=len(ps);ps+=ps[-1:]*(3-np)
                nc.zero_()
                from lighthead.bounds.screening.refine_balance_policy import balance_config
                balance=balance_config(m,n,profile_counts=profile_counts) if getattr(self,"refine_balance_enabled",True) else None
                if balance is not None and np in (2,3):
                    from lighthead.bounds.screening.refine_balance import launch_balanced
                    balance_state=launch_balanced(self,hp,an,hn,src,ct,planes,zl,zh,lo,hi,t,dst,nc,bad,
                        rowwise=rowwise,actual_m=actual_m,config=balance)
                else:
                    refine_three[(self.ctas,m)](hp,an,hn,src,ct,*[z for p in ps for z in p],self.wn,zl,zh,lo,hi,t,dst,nc,bad,bad,bad,bad,bad,bad,bad,bad,bad,n,d,self.g,self.ng,self.acc,db,gb,self.ctas,False,np,rowwise,False,ActualM=actual_m,SKIP_EMPTY=True,num_warps=self.warps,enable_fp_fusion=False)
                src,ct=dst,nc
        elif self.pipeline=='split':
            for p,s,r,_,b,_mul in self.planes:
                nc.zero_()
                refine_emit[(self.ctas,m)](hp,an,hn,src,ct,p,s,r,self.wn,zl,zh,lo,hi,t,dst,nc,bad,n,d,self.g,self.ng,b,self.acc,db,gb,self.ctas,rowwise,ActualM=actual_m,SKIP_EMPTY=early is not None,num_warps=self.warps,enable_fp_fusion=False)
                src,dst=dst,src;ct,nc=nc,ct
                if profile_counts:stage_counts.append(ct.clone())
                if snapshots:stages.append((lo.clone(),hi.clone(),ct.clone()))
        else:
            ps=[p[:3] for p in self.planes];np=len(ps);ps+=ps[-1:]*(3-np)
            if snapshots:
                ml=lo.clone();mu=hi.clone();mi=torch.empty_like(src);mc=torch.zeros_like(ct)
                ml2=lo.clone();mu2=hi.clone();mi2=torch.empty_like(src);mc2=torch.zeros_like(ct)
            else:
                ml=mu=mi=ml2=mu2=mi2=bad
                mc=torch.zeros_like(ct) if profile_counts else bad
                mc2=torch.zeros_like(ct) if profile_counts else bad
            from lighthead.bounds.screening.refine_balance_policy import balance_config
            balance=balance_config(m,n,snapshots=snapshots,profile_counts=profile_counts) if getattr(self,"refine_balance_enabled",True) else None
            if balance is not None and np in (2,3):
                from lighthead.bounds.screening.refine_balance import launch_balanced
                balance_state=launch_balanced(self,hp,an,hn,src,ct,self.planes,zl,zh,lo,hi,t,dst,nc,bad,
                    rowwise=rowwise,actual_m=actual_m,config=balance)
            else:
                refine_three[(self.ctas,m)](hp,an,hn,src,ct,*[z for p in ps for z in p],self.wn,zl,zh,lo,hi,t,dst,nc,ml,mu,mi,mc,ml2,mu2,mi2,mc2,bad,n,d,self.g,self.ng,self.acc,db,gb,self.ctas,snapshots,np,rowwise,profile_counts,ActualM=actual_m,SKIP_EMPTY=early is not None,num_warps=self.warps,enable_fp_fusion=False)
            if snapshots:
                stages.append((ml,mu,mc))
                if np==3:stages.append((ml2,mu2,mc2))
            src,ct=dst,nc
            if profile_counts:stage_counts=[mc,mc2,ct]
            if snapshots:stages.append((lo.clone(),hi.clone(),ct.clone()))
        if head_events is not None:head_events[4].record()
        if sparse:
            counts=sparse_validate_mask(lo,hi,sm,t,mask,src,ct,bad,seed_count,
                                        rowwise=rowwise,actual_m=actual_m)
        else:
            counts=torch.zeros_like(ct)
            validate_mask[(tr.cdiv(n,512),m)](lo,hi,sm,t,mask,counts,bad,n,512,rowwise,prune_bounds,ActualM=actual_m,num_warps=4)
        validate_meta[(m,)](x,sl,su,t,initial,ct,counts,bad,n,d,seed_count,db,tr.next_power_of_2(max(2,seed_count)),rowwise,ActualM=actual_m,num_warps=4)
        if head_events is not None:head_events[5].record()
        return dict(early_tokens=early,refine_balance=balance_state,stage_counts=stage_counts,mask=mask,lower=lo,upper=hi,seed=seed,seed_values=sv,seed_mask=sm,seed_lower=sl,seed_upper=su,threshold=t,initial=initial,terminal=ct,terminal_lists=list(src.unbind(0)),terminal_ids=src,ok=(bad==0 if rowwise else bad[0]==0),counts=counts,hn=hn,stages=stages,bad=bad,domain_bad=domain_bad)
