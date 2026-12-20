"""Single graph, independent per-row compact sampler certificates and native Gumbel.
On any inconclusive row use candidate-only native filtering; a split tie or
malformed contract falls back to full-stock batch, never a compact approximation.
"""
import inspect
import torch
import triton as tr
from lighthead.native.precision.guard import fp32
from lighthead.core.compact.graph import qualify_temperature
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature,gumbel_sample
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
from .sampler_kernels import certify_rows,sample_rows
from . import kernels as k

def check_native():
    source=inspect.getsource(apply_top_k_top_p_pytorch)
    if not all(s in source for s in ('descending=False','logits_sort < top_k_mask','logits_sort.softmax','torch.cumsum','probs_sum <= 1 - p','top_p_mask[:, -1] = False','logits.scatter_')):raise RuntimeError('Native filter contract changed; do not use certificate')

class BatchSampler:
    def __init__(self,m,n,cap,device,topk,p,temp,fp64=False,dynamic=False,dtype=None,filtered_buffer=None):
        check_native()
        if not (1<=topk<=cap<=4096 and 0<p<=1 and temp>0):raise ValueError('unsupported sampling parameters')
        self.actual_m=None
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
            certify_rows[(self.m,)](self.scaled,keys,head_good,self.force,self.threshold,self.good,self.reason,self.cap,self.n,self.k,self.p,fp32(1.-self.p),b,self.K,self.P,True,ActualM=self.actual_m,num_warps=4,enable_fp_fusion=False)
            sample_rows[(self.m,)](self.scaled,keys,self.threshold,self.good,self.mapping,self.seeds,self.pos,self.token,self.cap,self.n,b,self.fp64,self.temperature,True,ActualM=self.actual_m,num_warps=4)
        else:
            certify_rows[(self.m,)](self.scaled,keys,head_good,self.force,self.threshold,self.good,self.reason,self.cap,self.n,self.k,self.p,fp32(1.-self.p),b,ActualM=self.actual_m,num_warps=4,enable_fp_fusion=False)
            sample_rows[(self.m,)](self.scaled,keys,self.threshold,self.good,self.mapping,self.seeds,self.pos,self.token,self.cap,self.n,b,self.fp64,ActualM=self.actual_m,num_warps=4)
    def finish_dynamic(self,head_good,stock,if_body,*,keys=None):
        """Finish a local serving draw without a host route decision.

        An inconclusive top-p cutoff can use the full-vocabulary sampler
        buffer with certified candidate logits. Recompute the head for an
        invalid candidate set or a tie split by native top-p.
        Distributed callers cannot put NCCL collectives inside this IF and
        therefore use DeferredSampler's own completion path.
        """
        from lighthead.integration.tensor_parallel.sync_kernels import select_route
        select_route[(1,)](head_good,self.good,self.reason,self.route,self.m,tr.next_power_of_2(self.m),num_warps=1)
        if keys is not None:
            if_body(self.route == 2, lambda: self.candidate_native(keys))
            if_body(self.route >= 2, lambda: self.native(stock()))
        else:
            if_body(self.route != 0, lambda: self.native(stock()))
        return self.token
    def execute(self,keys,values,head_good,full,stock,if_body,*,transform_full=None,profile=None,compact_dense=False):
        self.scaled.copy_(values)
        self.certify_and_draw(keys,head_good)
        self.route.zero_()
        if profile:profile.mark('compact_end')
        if self.dynamic:
            if profile:raise ValueError('TP1 timed diagnostics use the fixed-request sampler')
            return self.finish_dynamic(head_good,stock,if_body,keys=keys)
        def full_head():self.native(transform_full(full) if transform_full is not None else full);self.route.fill_(3)
        def full_recompute():
            self.native(stock());self.route.copy_(torch.where(self.route==2,2,4))
        if_body(head_good&(self.reason==1).any()&(self.reason!=4).all(),lambda:self.candidate_native(keys))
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
        self.native(self.filtered,already_scaled=True)
        vs,perm=self.scaled.sort(dim=1);ids=keys.gather(1,perm).long();valid=(ids>=0)&(ids<self.n)
        kept=torch.isfinite(self.filtered.gather(1,ids.clamp(0,self.n-1)))&valid
        split=((vs[:,1:]==vs[:,:-1])&torch.isfinite(vs[:,1:])&(kept[:,1:]!=kept[:,:-1])).any()
        self.route.copy_(torch.where(split,2,1))

    def materialize(self,keys):
        if int(self.route.item())!=0:return self.filtered.clone()
        out=torch.full_like(self.filtered,-torch.inf);vals=torch.where(self.scaled>=self.threshold[:,None],self.scaled,-torch.inf)
        k.scatter[(tr.cdiv(self.cap,128),self.m)](keys,vals,out,self.n,self.cap,128,num_warps=4)
        return out
