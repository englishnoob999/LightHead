"""Single graph, independent per-row compact sampler certificates and native Gumbel.
On any inconclusive row use candidate-only native filtering; a split tie or
malformed contract falls back to full-stock batch, never a compact approximation.
"""
import inspect
import os
from functools import lru_cache
import torch
import triton as tr
from lighthead.native.precision.guard import fp32
from lighthead.core.compact.graph import qualify_temperature
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature,gumbel_sample
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
from .sampler_kernels import certify_rows,sample_rows
from . import kernels as k

def check_native(*,strict=None):
    if strict is None:strict=os.getenv('LIGHTHEAD_MODE','strict')!='performance'
    _check_native(bool(strict))


@lru_cache(maxsize=2)
def _check_native(strict):
    if strict:
        source=inspect.getsource(apply_top_k_top_p_pytorch)
        if not all(s in source for s in ('descending=False','logits_sort < top_k_mask','logits_sort.softmax','torch.cumsum','probs_sum <= 1 - p','top_p_mask[:, -1] = False','logits.scatter_')):raise RuntimeError('Native filter contract changed; do not use certificate')
        return
    # Check native filter behavior once, rather than source spelling for every
    # graph. Tie retention and top-p-after-top-k must still match.
    z=torch.tensor([[5,4,3,2,1],[2,2,1,0,-1],[3,2,1,0,-1],
                    [5,4,3,2,1],[0,0,0,0,0]],dtype=torch.float32)
    k=torch.tensor([2,1,5,2,3],dtype=torch.int64)
    p=torch.tensor([1.,1.,.8,.6,1.],dtype=torch.float32)
    mask=torch.tensor([[1,1,0,0,0],[1,1,0,0,0],[1,1,0,0,0],
                       [1,0,0,0,0],[1,1,1,1,1]],dtype=torch.bool)
    expected=z.masked_fill(~mask,-torch.inf)
    actual=apply_top_k_top_p_pytorch(z.clone(),k,p,allow_cpu_sync=False)
    if not torch.equal(actual,expected):
        raise RuntimeError('Native top-k/top-p behavior changed; do not use certificate')

class BatchSampler:
    def __init__(self,m,n,cap,device,topk,p,temp,fp64=False,dynamic=False,dtype=None,filtered_buffer=None):
        check_native()
        if not (1<=topk<=cap<=4096 and 0<p<=1 and temp>0):raise ValueError('unsupported sampling parameters')
        self.actual_m=None
        self.direct_done=None;self.direct_tokens=None
        self.candidate_query_rescue=bool(dynamic and os.getenv("LIGHTHEAD_SERVING_CANDIDATE_RESCUE","1")!="0")
        self.m=m;self.n=n;self.cap=cap;self.p=fp32(p);self.temp=fp32(temp);self.k=topk;self.fp64=fp64;self.dynamic=dynamic
        qualify_temperature(self.temp,cap,device,dtype)
        self.mapping=torch.arange(m,device=device,dtype=torch.int32)
        self.seeds=torch.zeros(m,device=device,dtype=torch.int64);self.pos=torch.zeros_like(self.seeds)
        self.temperature=torch.full((m,),self.temp,device=device,dtype=torch.float32);self.K=torch.full((m,),topk,device=device,dtype=torch.int32)
        self.P=None if self.p==1. and not dynamic else torch.full((m,),self.p,device=device,dtype=torch.float32)
        self.scaled=torch.empty((m,cap),device=device,dtype=torch.float32)
        if filtered_buffer is not None:
            if filtered_buffer.shape!=(m,n) or filtered_buffer.dtype!=torch.float32 or filtered_buffer.device!=self.scaled.device or not filtered_buffer.is_contiguous():
                raise ValueError('shared filtered logits buffer contract')
            self.filtered=filtered_buffer
        else:self.filtered=torch.empty((m,n),device=device,dtype=torch.float32)
        self.threshold=torch.empty(m,device=device,dtype=torch.float32);self.good=torch.empty(m,device=device,dtype=torch.bool);self.reason=torch.empty(m,device=device,dtype=torch.int32)
        self.force=torch.zeros((),device=device,dtype=torch.bool);self.token=torch.zeros(m,device=device,dtype=torch.int64);self.route=torch.zeros((),device=device,dtype=torch.int32)
    def native(self,logits,already_scaled=False):
        if not already_scaled:
            self.filtered.copy_(logits)
            if self.dynamic or self.temp!=1.:apply_temperature(self.filtered,self.mapping,self.temperature)
        result=apply_top_k_top_p_pytorch(self.filtered,self.K,self.P,allow_cpu_sync=False)
        self.filtered.copy_(result)
        self.token.copy_(gumbel_sample(self.filtered,self.mapping,self.temperature,self.seeds,self.pos,apply_temperature=False,is_drafting=False,use_fp64=self.fp64).reshape(-1))
    def certify_and_draw(self,keys,head_good):
        if self.dynamic or self.temp!=1.:apply_temperature(self.scaled,self.mapping,self.temperature)
        b=tr.next_power_of_2(self.cap)
        if self.dynamic:
            certify_rows[(self.m,)](self.scaled,keys,head_good,self.force,self.threshold,self.good,self.reason,self.cap,self.n,self.k,self.p,fp32(1.-self.p),b,self.K,self.P,True,ActualM=self.actual_m,DirectDone=self.direct_done,num_warps=4,enable_fp_fusion=False)
            sample_rows[(self.m,)](self.scaled,keys,self.threshold,self.good,self.mapping,self.seeds,self.pos,self.token,self.cap,self.n,b,self.fp64,self.temperature,True,ActualM=self.actual_m,DirectDone=self.direct_done,num_warps=4)
        else:
            certify_rows[(self.m,)](self.scaled,keys,head_good,self.force,self.threshold,self.good,self.reason,self.cap,self.n,self.k,self.p,fp32(1.-self.p),b,ActualM=self.actual_m,DirectDone=self.direct_done,num_warps=4,enable_fp_fusion=False)
            sample_rows[(self.m,)](self.scaled,keys,self.threshold,self.good,self.mapping,self.seeds,self.pos,self.token,self.cap,self.n,b,self.fp64,ActualM=self.actual_m,DirectDone=self.direct_done,num_warps=4)
    def compact_draw(self,keys,values,head_good,if_body,*,skip_all_direct=False):
        """Optional flat GPU IF around the old compact sampler kernels."""
        def compact():
            self.scaled.copy_(values)
            self.certify_and_draw(keys,head_good)
        if not skip_all_direct or self.direct_done is None:
            compact()
            return
        need=torch.empty((),device=self.scaled.device,dtype=torch.bool)
        k.plan_direct_compact[(1,)](self.direct_done,head_good,self.force,
            self.threshold,self.good,self.reason,need,self.m,
            tr.next_power_of_2(self.m),self.actual_m,num_warps=1)
        # The decision is on device and never encloses route/fallback IFs.
        # Warmup may execute this child even for all-direct rows; it writes
        # the same neutral certificate state, and restore still happens later.
        if_body(need,compact)

    def restore_direct_tokens(self):
        # On a full-Stock route keep the Stock result untouched. Candidate
        # rescue may run on the internal dummy rows, so restore independently
        # proven tokens only on successful compact/candidate rescue routes.
        if self.direct_done is not None:
            k.restore_direct_tokens[(1,)](self.direct_done,self.direct_tokens,self.token,
                self.route,self.m,tr.next_power_of_2(self.m),num_warps=1)

    def enable_query_rescue(self,q,dtype):
        # One bounded child graph, not M per-row CUDA graphs. Both dense
        # routes are mutually exclusive, so reuse the prefix of filtered scratch.
        # Compact candidate values and accepted draws remain independent.
        if not 1<=q<self.m:raise ValueError('invalid TP1 query rescue geometry')
        dev=self.scaled.device
        self.rescue=BatchSampler(q,self.n,self.cap,dev,self.k,self.p,self.temp,self.fp64,self.dynamic,dtype,filtered_buffer=self.filtered[:q])
        self.rescue_ids=torch.zeros(q,device=dev,dtype=torch.int64)
        self.rescue_count=torch.zeros((),device=dev,dtype=torch.int32)
        self.rescue_flag=torch.zeros((),device=dev,dtype=torch.bool)
        self.candidate_flag=torch.zeros_like(self.rescue_flag)

    def plan_query_rescue(self,head_good):
        q=self.rescue.m
        k.plan_query_rescue[(1,)](self.reason,head_good,self.rescue_ids,self.rescue_count,self.rescue_flag,self.candidate_flag,self.m,q,tr.next_power_of_2(self.m),self.actual_m,num_warps=1)
        return self.rescue_flag

    def stage_query_rescue(self):
        # Shared RNG/parameter staging for full and candidate-only rescue.
        q=self.rescue;ids=self.rescue_ids
        req=self.mapping.index_select(0,ids).long()
        q.seeds.copy_(self.seeds.index_select(0,req))
        q.pos.copy_(self.pos.index_select(0,ids))
        q.temperature.copy_(self.temperature.index_select(0,req))
        q.K.copy_(self.K.index_select(0,req))
        if q.P is not None:q.P.copy_(self.P.index_select(0,req))
        return q,ids

    def query_native(self,x,project):
        q,ids=self.stage_query_rescue()
        q.native(project(x.index_select(0,ids)))
        k.scatter_query_tokens[(1,)](ids,self.rescue_count,q.token,self.token,q.m,tr.next_power_of_2(q.m),num_warps=1)
        self.route.fill_(5)

    def query_candidate_native(self,keys):
        # reason=1 with head_good: complete finite-k support, only the
        # compact sampler is inconclusive. Reuse the actual already-scaled
        # candidate scores instead of reading the dense LM-head weights.
        q,ids=self.stage_query_rescue()
        q.scaled.copy_(self.scaled.index_select(0,ids))
        q.candidate_native(keys.index_select(0,ids))
        # A native split tie may depend on omitted logits; never commit that
        # packet. Route 4 goes directly to original full-M Stock recompute.
        good=q.route==1
        safe_count=torch.where(good,self.rescue_count,0)
        k.scatter_query_tokens[(1,)](ids,safe_count,q.token,self.token,q.m,tr.next_power_of_2(q.m),num_warps=1)
        self.route.copy_(torch.where(good,5,4))

    def finish_dynamic(self,head_good,stock,if_body,*,keys=None,query=None):
        """Finish a local serving draw without a host route decision.

        An inconclusive top-p cutoff can use the full-vocabulary sampler
        buffer with certified candidate logits. Recompute the head for an
        invalid candidate set or a tie split by native top-p.
        Distributed callers cannot put NCCL collectives inside this IF and
        therefore use DeferredSampler's own completion path.
        """
        from lighthead.integration.tensor_parallel.sync_kernels import select_route
        select_route[(1,)](head_good,self.good,self.reason,self.route,self.m,tr.next_power_of_2(self.m),num_warps=1)
        if query is not None:
            flag=self.plan_query_rescue(head_good)
            if keys is not None and self.candidate_query_rescue:
                if_body(flag,lambda:self.query_candidate_native(keys))
            else:if_body(flag,lambda:self.query_native(*query))
        if keys is not None:
            if_body(self.route == 2, lambda: self.candidate_native(keys))
            if_body((self.route>=2)&(self.route<=4), lambda: self.native(stock()))
        else:
            if_body(self.route != 0, lambda: self.native(stock()))
        return self.token
    def execute(self,keys,values,head_good,full,stock,if_body,*,transform_full=None,profile=None,compact_dense=False,query=None,skip_all_direct=False):
        self.compact_draw(keys,values,head_good,if_body,skip_all_direct=skip_all_direct)
        self.route.zero_()
        if profile:profile.mark('compact_end')
        if self.dynamic:
            if profile:raise ValueError('TP1 timed diagnostics use the fixed-request sampler')
            return self.finish_dynamic(head_good,stock,if_body,keys=keys,query=query)
        def full_head():self.native(transform_full(full) if transform_full is not None else full);self.route.fill_(3)
        def full_recompute():
            self.native(stock());self.route.copy_(torch.where(self.route==2,2,4))
        if query is not None:
            partial=self.plan_query_rescue(head_good)
            candidate=self.candidate_flag
        else:
            candidate=head_good&(self.reason==1).any()&(self.reason!=4).all()
        if_body(candidate,lambda:self.candidate_native(keys))
        # Only selected queries are overwritten; already-certified draws survive.
        if query is not None:if_body(partial,lambda:self.query_native(*query))
        if profile:profile.mark('candidate_rescue_end')
        if compact_dense:
            # Both head and sampler rejection require identical stock logits
            # and filtering. One captured body avoids a second dense sort's
            # private graph arena. Candidate rescue and split-tie checks above
            # are unchanged, including the full recomputation after a split.
            if profile:profile.mark('dense_sampler_end')
            retry=head_good&((self.reason==4).any()|(self.route==2))
            def dense():
                self.native(stock())
                self.route.copy_(torch.where(head_good,torch.where(self.route==2,2,4),3))
            if_body(~head_good|retry,dense)
        else:
            if_body(~head_good,full_head)
            if profile:profile.mark('dense_sampler_end')
            if_body(head_good&((self.reason==4).any()|(self.route==2)),full_recompute)
        if profile:profile.mark('dense_recompute_end')
    def candidate_native(self, keys):
        self.filtered.fill_(-torch.inf)
        k.scatter[(tr.cdiv(self.cap,128),self.m)](keys,self.scaled,self.filtered,self.n,self.cap,128,num_warps=4)
        if self.actual_m is not None:
            # Native filtering must see a finite logit even on ignored rows.
            # The compact keys remain invalid so split-tie accounting stays neutral.
            k.dummy_finite[(self.m,)](self.filtered,self.actual_m,self.n,num_warps=1)
        if self.direct_done is not None:
            k.dummy_direct_rows[(self.m,)](self.filtered,self.direct_done,self.n,num_warps=1)
        self.native(self.filtered,already_scaled=True)
        vs,perm=self.scaled.sort(dim=1);ids=keys.gather(1,perm).long();valid=(ids>=0)&(ids<self.n)
        kept=torch.isfinite(self.filtered.gather(1,ids.clamp(0,self.n-1)))&valid
        split=((vs[:,1:]==vs[:,:-1])&torch.isfinite(vs[:,1:])&(kept[:,1:]!=kept[:,:-1])).any()
        self.route.copy_(torch.where(split,2,1))

    def materialize(self,keys):
        route=int(self.route.item())
        if route not in (0,5):return self.filtered.clone()
        out=torch.full_like(self.filtered,-torch.inf);vals=torch.where(self.scaled>=self.threshold[:,None],self.scaled,-torch.inf)
        k.scatter[(tr.cdiv(self.cap,128),self.m)](keys,vals,out,self.n,self.cap,128,num_warps=4)
        if route==5:
            count=int(self.rescue_count.item())
            out.index_copy_(0,self.rescue_ids[:count],self.rescue.filtered[:count])
        return out
