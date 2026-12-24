"""Reuse TP1 BatchSampler certificate, Gumbel kernel and candidate native fallback.
Full-stock fallback is deferred to the distributed caller; no collective in IF.
"""
import os
import torch
import triton as tr
from lighthead.integration.graph_runtime.conditional import capture_if
from lighthead.sampling.sampler import BatchSampler
from lighthead.sampling.sampler_kernels import certify_rows,sample_rows
from lighthead.sampling import kernels as k
from lighthead.native.precision.guard import fp32
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature,gumbel_sample
from .packet import encode
from .wire import decode_into

class DeferredSampler(BatchSampler):
    def __init__(self,m,n,local_cap,device,topk,p,temp,fp64=False,sync_rows=None,graph=True,sync_allow_pad=False,dynamic=False,query_fallback=False,dtype=torch.float16,softcap=None):
        super().__init__(m,n,2*local_cap,device,topk,p,temp,fp64,dynamic=dynamic,dtype=dtype)
        self.native_dtype=dtype;self.softcap=softcap;self.wire_actual_m=None
        self.query_fallback=query_fallback
        self.sampler_rescue=os.getenv("LIGHTHEAD_TP2_SAMPLER_RESCUE","1")!="0"
        # Raw FP16 values remain strictly ordered throughout supported
        # positive temperature scaling; unlike BF16/softcap there is no
        # post-packing rounding collapse into newly omitted cutoff ties.
        self.token_repair=(dtype==torch.float16 and softcap is None and
            os.getenv("LIGHTHEAD_TP2_TOKEN_REPAIR","1")!="0")
        self.rescue_diagnostics=any(os.getenv(k)=="1" for k in ("LIGHTHEAD_TP2_SERVING_PROFILE","LIGHTHEAD_TP2_SERVING_DIAGNOSTICS","LIGHTHEAD_TP2_SERVING_SHADOW"))
        self.spec_filter_buffers={}
        self.native_tie_policy=0
        if query_fallback and dynamic:
            from lighthead.native.lt_backend.spec_compact_path import native_topk_tie_policy
            self.native_tie_policy=native_topk_tie_policy(n,str(device))
        self.row_kind=torch.zeros(m,device=device,dtype=torch.int32) if query_fallback else None
        self.local_cap=local_cap;self.sync_rows=sync_rows;self.sync_rank_major=False;self.sync_allow_pad=sync_allow_pad
        if sync_rows is not None and (local_cap<topk or (not sync_allow_pad and local_cap!=topk) or sync_rows<m):raise ValueError("sync mode requires valid fixed-width wire")
        # Valid warm-up packet to compile candidate fallback safely (no duplicate IDs).
        ids=torch.arange(local_cap,device=device,dtype=torch.int32).expand(m,-1)
        vals=torch.zeros((m,local_cap),device=device,dtype=dtype)
        good=torch.ones((),device=device,dtype=torch.bool)
        a=encode(ids,vals,good,n);b=encode(ids+n//2,vals,good,n)
        if sync_rows is not None:
            from .sync_wire import reference_attach
            a=reference_attach(a,self.seeds,self.pos,sync_rows);b=reference_attach(b,self.seeds,self.pos,sync_rows)
        self.packet=torch.cat((a,b),dim=1)
        self.graph=None
        if not graph:return
        side=torch.cuda.Stream(device=device);side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side):self.execute_deferred(lambda pred,body:body())
        torch.cuda.current_stream(device).wait_stream(side);torch.cuda.synchronize(device)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):self.execute_deferred(lambda pred,body:capture_if(self.graph,pred,body))
    def execute_deferred(self,if_body):
        self.keys=torch.empty((self.m,self.cap),device=self.packet.device,dtype=torch.int32)
        if self.sync_rows is None:
            self.head_good=decode_into(self.packet,self.keys,self.scaled,self.n,self.local_cap,dtype=self.native_dtype)
        else:
            from .sync_kernels import decode_sync
            self.head_good,self.sync_ready=decode_sync(self.packet,self.keys,self.scaled,self.seeds,self.pos,self.n,self.local_cap,rank_major=self.sync_rank_major,topk=self.k,allow_pad=self.sync_allow_pad,params=(self.K,self.P,self.temperature) if self.dynamic else None,row_kind=self.row_kind,dtype=self.native_dtype,actual_m=self.wire_actual_m)
        if self.softcap is not None:
            self.scaled.copy_(self.softcap.compact(self.scaled.to(self.native_dtype),self.keys,self.n))
        if self.query_fallback:
            # Padded rows are neutral and must not trigger an otherwise
            # unnecessary full Stock route.
            self.actual_m=self.wire_actual_m
            if self.dynamic or self.temp!=1.:
                apply_temperature(self.scaled,self.mapping,self.temperature)
            from .sync_kernels import mark_incomplete
            kth=torch.empty_like(self.threshold)
            tie_limit=torch.empty_like(self.reason)
            b=tr.next_power_of_2(self.cap)
            if self.dynamic:
                certify_rows[(self.m,)](self.scaled,self.keys,self.head_good,self.force,self.threshold,self.good,self.reason,self.cap,self.n,self.k,self.p,fp32(1.-self.p),b,self.K,self.P,True,ActualM=self.actual_m,TOPK_TIE_POLICY=self.native_tie_policy,TopKThreshold=kth,TopKTieLimit=tie_limit,num_warps=4,enable_fp_fusion=False)
                sample_rows[(self.m,)](self.scaled,self.keys,self.threshold,self.good,self.mapping,self.seeds,self.pos,self.token,self.cap,self.n,b,self.fp64,self.temperature,True,ActualM=self.actual_m,TopKThreshold=kth,TopKTieLimit=tie_limit,num_warps=4)
            else:
                certify_rows[(self.m,)](self.scaled,self.keys,self.head_good,self.force,self.threshold,self.good,self.reason,self.cap,self.n,self.k,self.p,fp32(1.-self.p),b,ActualM=self.actual_m,TopKThreshold=kth,num_warps=4,enable_fp_fusion=False)
                sample_rows[(self.m,)](self.scaled,self.keys,self.threshold,self.good,self.mapping,self.seeds,self.pos,self.token,self.cap,self.n,b,self.fp64,ActualM=self.actual_m,num_warps=4)
            # A full shard packet can truncate a cutoff tie. In that case
            # even full-width candidate filtering cannot reconstruct support.
            # Softcap may collapse distinct raw values to one tie after packing;
            # BF16 subnormals can also merge after extreme temperature scaling.
            # Only the FP16/no-softcap wire admits the sorted truncation proof.
            self.query_incomplete=torch.empty_like(self.good) if self.rescue_diagnostics else None
            self.query_truncated=torch.empty_like(self.good) if self.token_repair else None
            mark_incomplete(self.keys,self.scaled,kth,self.head_good,self.good,self.reason,self.local_cap,self.n,self.actual_m,tie_limit=tie_limit,row_kind=self.row_kind if self.softcap is None and self.native_dtype==torch.float16 else None,tie_policy=self.native_tie_policy,incomplete=self.query_incomplete,truncated=self.query_truncated)
        else:self.certify_and_draw(self.keys,self.head_good)
        if self.query_fallback:
            self.finish_query_sampler(if_body)
            return
        if self.sync_rows is not None:
            # Shared deterministic certificate only: an inconclusive top-p
            # cutoff goes to full Stock, never rank-local native route voting.
            from .sync_kernels import select_route
            select_route[(1,)](self.head_good,self.good,self.reason,self.route,self.m,tr.next_power_of_2(self.m),num_warps=1)
            return
        self.route.copy_(torch.where(~self.head_good,3,torch.where((self.reason==4).any(),4,0)))
        def candidate():
            self.filtered.fill_(-torch.inf)
            k.scatter[(tr.cdiv(self.cap,128),self.m)](self.keys,self.scaled,self.filtered,self.n,self.cap,128,num_warps=4)
            self.native(self.filtered,already_scaled=True)
            vs,perm=self.scaled.sort(dim=1);ids=self.keys.gather(1,perm).long();valid=(ids>=0)&(ids<self.n)
            kept=torch.isfinite(self.filtered.gather(1,ids.clamp(0,self.n-1)))&valid
            split=((vs[:,1:]==vs[:,:-1])&torch.isfinite(vs[:,1:])&(kept[:,1:]!=kept[:,:-1])).any()
            self.route.copy_(torch.where(split,2,1))
        if_body(self.head_good&(self.reason==1).any()&(self.reason!=4).all(),candidate)
    def finish_query_sampler(self,if_body):
        # Only reason=1 with complete, valid top-k support is eligible.
        # Reconstruct full-vocabulary logits for unresolved rows alone and
        # use the installed native filter, retaining the cache across capture.
        # opt-out goes to Stock, not the old unqualified compact PyTorch path.
        from .sync_kernels import query_sampler_plan,plan_sampler_rescue
        self.query_token_repair=torch.empty_like(self.good) if self.token_repair else torch.zeros_like(self.good)
        self.query_rescue_failure=torch.zeros_like(self.reason) if self.rescue_diagnostics else None
        if self.token_repair:
            from .sampler_token import repair_packet_tokens
            repair_packet_tokens(self)
        retry=torch.empty_like(self.good)
        retry_flag=torch.empty((),device=self.good.device,dtype=torch.bool)
        query_sampler_plan(self.head_good,self.good,self.reason,retry,retry_flag,self.route)
        self.query_sampler_retry=retry
        if not self.sampler_rescue:
            self.route.copy_(torch.where(retry_flag&(self.route==0),2,self.route))
            return
        ids=torch.empty(self.m,device=self.keys.device,dtype=torch.int64)
        count=torch.empty((),device=self.keys.device,dtype=torch.int32)
        sizes=tuple(sorted({min(self.m,4),self.m}))
        flags=torch.empty(len(sizes),device=self.keys.device,dtype=torch.bool)
        plan_sampler_rescue(retry,retry_flag,ids,count,flags,sizes)
        for i,q in enumerate(sizes):
            if_body(flags[i],lambda q=q:self.native_sampler_rescue(ids[:q],count))

    def native_sampler_rescue(self,ids,count):
        from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
        from lighthead.native.lt_backend.spec_compact_path import filter_scaled
        from .sync_kernels import rescue_support_status
        q=ids.numel();dev=ids.device
        active=torch.arange(q,device=dev)<count
        keys=self.keys.index_select(0,ids)
        values=self.scaled.index_select(0,ids)
        # Inactive slots (and unconditional graph warm-up) are well-defined.
        keys=torch.where(active[:,None],keys,self.n).contiguous()
        native_k=torch.where(active,self.K.index_select(0,ids),1).contiguous()
        native_p=None if self.P is None else torch.where(active,self.P.index_select(0,ids),1.).contiguous()
        dense=self.filtered[:q]
        dense.fill_(-torch.inf)
        k.scatter[(tr.cdiv(self.cap,128),q)](keys,values,dense,self.n,self.cap,128,num_warps=4)
        dense[:,:1].masked_fill_(~active[:,None],0.)
        if self.dynamic:result=filter_scaled(dense,native_k,native_p,owner=self)
        else:result=apply_top_k_top_p_pytorch(dense,native_k,native_p,allow_cpu_sync=False)
        dense.copy_(result)
        # A split cutoff tie can depend on full input ordering. Reject it,
        # as well as unsupported/non-prefix/native-modified filtered scores.
        failure=rescue_support_status(keys,values,dense,active,self.n,native_k,self.native_tie_policy)
        safe=failure==0
        if self.query_rescue_failure is not None:
            k.scatter_query_tokens[(1,)](ids,count,failure,self.query_rescue_failure,q,tr.next_power_of_2(q),num_warps=1)
        req=self.mapping.index_select(0,ids).long()
        seeds=self.seeds.index_select(0,req)
        positions=self.pos.index_select(0,ids)
        temp=self.temperature.index_select(0,req)
        tokens=gumbel_sample(dense,torch.arange(q,device=dev,dtype=torch.int32),temp,seeds,positions,apply_temperature=False,is_drafting=False,use_fp64=self.fp64).reshape(-1)
        success=safe.all()
        k.scatter_query_tokens[(1,)](ids,torch.where(success,count,0),tokens,self.token,q,tr.next_power_of_2(q),num_warps=1)
        self.route.copy_(torch.where(success,self.route,4))

    def run(self,packet,seeds=None,pos=None):
        self.packet.copy_(packet)
        if self.sync_rows is None:
            self.seeds.copy_(seeds);self.pos.copy_(pos)
        self.graph.replay()
        return self.token
