"""Stage request parameters and certify the candidate support before scattering.

Only raw native FP16/BF16 logits are returned. The native vLLM sampler retains responsibility
for temperature, filtering, rejection probabilities and RNG. Inconclusive
compact top-p may reuse certified raw candidates; unsafe rows take the dense head.
"""
import torch
import triton as tr
import triton.language as tl
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature
from lighthead.sampling.sampler_kernels import certify_rows


@tr.jit(do_not_specialize=["real"])
def _stage(Mapping,K,P,T,OutK,OutP,OutT,
           real,M:tl.constexpr,B:tl.constexpr,ActualM=None):
    row=tl.arange(0,B)
    if ActualM is not None:tl.store(ActualM,real)
    req=tl.load(Mapping+tl.where(row<real,row,0),row<M,0)
    tl.store(OutK+row,tl.load(K+req,row<M,1),row<M)
    tl.store(OutP+row,tl.load(P+req,row<M,1.),row<M)
    tl.store(OutT+row,tl.load(T+req,row<M,1.),row<M)


def stage_sampling(path,rows,mapping,k,p,temp):
    _stage[(1,)](mapping,k,p,temp,path.spec_k,path.spec_p,path.spec_temperature,
                rows,path.m,tr.next_power_of_2(path.m),getattr(path,"spec_actual_m",None),num_warps=4)


def init_sampling(path,x,k):
    m=x.shape[0];dev=x.device
    path.spec_max_k=k
    path.spec_k=torch.full((m,),k,dtype=torch.int32,device=dev)
    path.spec_p=torch.full((m,),.95,dtype=torch.float32,device=dev)
    path.spec_temperature=torch.full((m,),.6,dtype=torch.float32,device=dev)
    path.spec_mapping=torch.arange(m,dtype=torch.int32,device=dev)
    path.spec_threshold=torch.empty(m,dtype=torch.float32,device=dev)
    path.spec_good=torch.empty(m,dtype=torch.bool,device=dev)
    path.spec_reason=torch.empty(m,dtype=torch.int32,device=dev)
    path.spec_scaled={c:torch.empty((m,c),dtype=torch.float32,device=dev) for c in path.active_caps}


def certify_support(path,keys,values,bad,cap,*,head_good=None,expected_count=None):
    scaled=path.spec_scaled[cap]
    scaled.copy_(values)
    apply_temperature(scaled,path.spec_mapping,path.spec_temperature)
    rowwise=head_good is not None
    if not rowwise:head_good=(bad[0]==0).reshape(())
    certify_rows[(path.m,)](scaled,keys,head_good,path.force,
        path.spec_threshold,path.spec_good,path.spec_reason,
        cap,path.n,path.spec_max_k,1.,0.,tr.next_power_of_2(cap),
        path.spec_k,path.spec_p,True,ROW_HEAD=rowwise,ExpectedCount=expected_count,
        TopKThreshold=getattr(path,"spec_k_threshold",None),
        TOPK_TIE_POLICY=getattr(path,"spec_native_ties",0),TopKTieLimit=getattr(path,"spec_k_tie_limit",None),
        num_warps=4,enable_fp_fusion=False)
    if not rowwise:bad.bitwise_or_((~path.spec_good).any().to(bad.dtype))


def topk_support_matches(stock,sparse,k):
    """Startup check all kth-cutoff ties and the original values of all retained IDs."""
    if stock.shape!=sparse.shape or stock.dtype!=sparse.dtype:
        return False
    finite=torch.isfinite(sparse)
    cutoff=stock.topk(k,dim=-1).values[:,-1:]
    expected=stock>=cutoff
    return bool(torch.all(~expected|finite).item() and
                torch.equal(sparse[finite].view(torch.int16),stock[finite].view(torch.int16)))


def topk_equivalent(stock,other,k):
    """Matching raw top-k values and ALL kth-cutoff ties, by original ID.

    Dense query rescue may differ in irrelevant below-cutoff logits because
    cuBLAS dispatches a smaller M. Those values cannot affect the finite-k
    target distribution, so do not reject a shape on that basis.
    """
    if stock.shape!=other.shape or stock.dtype!=other.dtype:
        return False
    a=stock>=stock.topk(k,dim=-1).values[:,-1:]
    b=other>=other.topk(k,dim=-1).values[:,-1:]
    return bool(torch.equal(a,b) and
                (a.sum(dim=-1)>=k).all().item() and
                torch.isfinite(stock[a]).all().item() and
                torch.equal(stock[a].view(torch.int16),other[a].view(torch.int16)))


def validate_sampling_projection(stock,sparse,k,*,support_only=False):
    """Empirical startup probe of the actual installed native filter."""
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
    if not (topk_equivalent(stock,sparse,k) if support_only else topk_support_matches(stock,sparse,k)):
        return False
    m=stock.shape[0];dev=stock.device
    ks=torch.full((m,),k,device=dev,dtype=torch.int32)
    ps=torch.full((m,),.95,device=dev,dtype=torch.float32)
    temps=torch.full((m,),.6,device=dev,dtype=torch.float32)
    mapping=torch.arange(m,device=dev,dtype=torch.int32)
    def filt(z):
        z=z.float()
        apply_temperature(z,mapping,temps)
        # Older vLLM builds do not expose the optional top-p-only hint.
        # Its default is valid for finite top-k too, so use the shared ABI.
        return apply_top_k_top_p(z,ks,ps)
    return torch.equal(filt(stock),filt(sparse))
