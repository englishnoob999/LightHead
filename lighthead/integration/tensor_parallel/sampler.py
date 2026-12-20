"""Reuse TP1 BatchSampler certificate, Gumbel kernel and candidate native fallback.
Full-stock fallback is deferred to the distributed caller; no collective in IF.
"""
import torch
import triton as tr
from lighthead.integration.graph_runtime.conditional import capture_if
from lighthead.sampling.sampler import BatchSampler
from lighthead.sampling.sampler_kernels import certify_rows,sample_rows
from lighthead.sampling import kernels as k
from lighthead.native.precision.guard import fp32
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature
from .packet import encode
from .wire import decode_into

class DeferredSampler(BatchSampler):
    def __init__(self,m,n,local_cap,device,topk,p,temp,fp64=False,sync_rows=None,graph=True,sync_allow_pad=False,dynamic=False,query_fallback=False,optimized_query=False,dtype=torch.float16,softcap=None):
        super().__init__(m,n,2*local_cap,device,topk,p,temp,fp64,dynamic=dynamic,dtype=dtype)
        self.native_dtype=dtype;self.softcap=softcap
        self.query_fallback=query_fallback
        self.optimized_query=optimized_query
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
            self.head_good,self.sync_ready=decode_sync(self.packet,self.keys,self.scaled,self.seeds,self.pos,self.n,self.local_cap,rank_major=self.sync_rank_major,topk=self.k,allow_pad=self.sync_allow_pad,params=(self.K,self.P,self.temperature) if self.dynamic else None,row_kind=self.row_kind,dtype=self.native_dtype)
        if self.softcap is not None:
            self.scaled.copy_(self.softcap.compact(self.scaled.to(self.native_dtype),self.keys,self.n))
        self.certify_and_draw(self.keys,self.head_good)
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
        # The packet already has a complete value-top-k up to tie breaking.
        # For inconclusive top-p only, filter the compact values (FP32).
        # Retain upstream Gumbel with original global vocabulary IDs.
        from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
        from .sync_kernels import select_route
        if self.optimized_query:
            from .sync_kernels import query_sampler_plan
            retry=torch.empty_like(self.good)
            retry_flag=torch.empty((),device=self.good.device,dtype=torch.bool)
            query_sampler_plan(self.head_good,self.good,self.reason,retry,retry_flag,self.route)
        else:
            retry=self.reason==1
            retry_flag=self.head_good&retry.any()&(self.reason!=4).all()
        self.query_sampler_retry=retry
        def compact_retry():
            vals=apply_top_k_top_p_pytorch(self.scaled.clone(),self.K,self.P,allow_cpu_sync=False).contiguous()
            threshold=torch.full_like(self.threshold,-torch.inf)
            b=tr.next_power_of_2(self.cap)
            if self.dynamic:
                sample_rows[(self.m,)](vals,self.keys,threshold,retry,self.mapping,self.seeds,self.pos,self.token,self.cap,self.n,b,self.fp64,self.temperature,True,num_warps=4)
            else:
                sample_rows[(self.m,)](vals,self.keys,threshold,retry,self.mapping,self.seeds,self.pos,self.token,self.cap,self.n,b,self.fp64,num_warps=4)
        if_body(retry_flag,compact_retry)
        if not self.optimized_query:
            select_route[(1,)](self.head_good,self.good|retry,self.reason,self.route,self.m,tr.next_power_of_2(self.m),num_warps=1)

    def run(self,packet,seeds=None,pos=None):
        self.packet.copy_(packet)
        if self.sync_rows is None:
            self.seeds.copy_(seeds);self.pos.copy_(pos)
        self.graph.replay()
        return self.token
