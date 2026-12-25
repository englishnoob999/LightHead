"""Device-only TP2 stochastic target recovery with bounded graph scratch.

Actual-M projection stays exact. Dense native filter/rejection is captured
only once per existing verifier bucket Q, not once per actual M. Raw logits
and FP32 filtering are explicitly preallocated and reused. All work after
the unconditional gather is local to each rank.
"""
import torch
import triton as tr
import triton.language as tl
from .device_fallback import ReplicatedHead
from lighthead.integration.graph_runtime.conditional import capture_if
from lighthead.native.qualification_tools.dispatch import bits_bad
from lighthead.native.lt_backend.spec_compact_path import (
    filter_dense,filter_scaled,native_filtered_row_results)
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature


@tr.jit
def _flags(Read,Flags):
    status=tl.load(Read)
    tl.store(Flags,(status!=1)&(status!=2))
    tl.store(Flags+1,status==2)


@tr.jit
def _sample_flag(Read,Flag):
    tl.store(Flag,tl.load(Read)!=1)


@tr.jit
def _pad_raw(Raw,Actual,N:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(1)
    if row>=tl.load(Actual):
        j=tl.program_id(0)*B+tl.arange(0,B)
        z=tl.load(Raw+j,j<N,0.)
        tl.store(Raw+row*N+j,z,j<N)


@tr.jit
def _write_result(A,T,Actual,OA,OT,Q:tl.constexpr,B:tl.constexpr):
    i=tl.arange(0,B)
    live=(i<Q)&(i<tl.load(Actual))
    tl.store(OA+i,tl.load(A+i,live,False),live)
    tl.store(OT+i,tl.load(T+i,live,-1),live)


@tr.jit
def _account(Read,Stats,M:tl.constexpr):
    status=tl.load(Read)
    i=tl.arange(0,8)
    direct=tl.where(status==1,tl.load(Read+1),0)
    rescue=tl.where(status==1,tl.load(Read+2),0)
    inc=tl.where(i==0,1,tl.where(i==1,M,tl.where(i==2,direct,
        tl.where(i==3,rescue,tl.where(i==4,tl.where(status==2,M,0),
        tl.where((status!=1)&(status!=2),M,0)))))).to(tl.int64)
    tl.store(Stats+i,tl.load(Stats+i,i<6,0)+inc,i<6)



class SpecBucketSampler:
    """One conditional dense sampler per existing compact-verifier Q.

    Native filtering/rejection is over the full original vocabulary with
    padded *rows*, not altered logits. Padding duplicates an actual row,
    so it never introduces an all-negative-infinity input. Qualification
    checks filtered FP32 bits and acceptance/correction at every actual M.
    """
    def __init__(self,verifier,raw,filtered,pool=None):
        self.verifier=verifier;self.raw=raw[:verifier.m];self.filtered=filtered[:verifier.m]
        self.spec_filter_buffers={};dev=raw.device
        self.flag=torch.empty((),device=dev,dtype=torch.bool)
        self.graph=torch.cuda.CUDAGraph()
        side=torch.cuda.Stream(device=dev);side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            self.raw.zero_()
            self.sample()
        torch.cuda.current_stream(dev).wait_stream(side);torch.cuda.synchronize(dev)
        with torch.cuda.graph(self.graph,pool=pool):
            _sample_flag[(1,)](verifier.read,self.flag,num_warps=1)
            capture_if(self.graph,self.flag,self.sample)

    def sample(self):
        v=self.verifier;q=v.m;n=v.n
        _pad_raw[(tr.cdiv(n,512),q)](self.raw,v.spec_actual_m,n,512,num_warps=4)
        self.filtered.copy_(self.raw)
        apply_temperature(self.filtered,v.mapping,v.spec_temperature)
        filtered=filter_scaled(self.filtered,v.spec_k,v.spec_p,owner=self)
        # Some native versions return a new buffer instead of mutating z.
        # Keep the actual filtered result in the shared external workspace.
        if filtered.data_ptr()!=self.filtered.data_ptr():self.filtered.copy_(filtered)
        a,t=native_filtered_row_results(self.filtered,v.spec_temperature,
            v.spec_next_draft,v.spec_seeds,v.spec_positions,v.fp64)
        _write_result[(1,)](a,t,v.spec_actual_m,v.spec_accept,v.spec_token,q,
            tr.next_power_of_2(q),num_warps=4)

    def replay(self):self.graph.replay()


class SpecDeviceFallback:
    """Actual-M projection/packet graph + a reusable bucket sampler graph.

    The per-M graph never captures the large native rejection temporaries.
    Only the bucket sampler contains them. Projection retains native
    F.linear at actual M and never pads or changes GEMM output geometry.
    """
    def __init__(self,head,path,verifier,rows,raw,stats,bucket,pool=None):
        self.head=head;self.path=path;self.verifier=verifier;self.rows=rows
        self.raw=raw[:rows];self.stats=stats
        self.bucket=bucket
        dev=raw.device
        self.flags=torch.empty(2,device=dev,dtype=torch.bool)
        self.graph=torch.cuda.CUDAGraph()
        side=torch.cuda.Stream(device=dev);side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            self.full();self.packet()
        torch.cuda.current_stream(dev).wait_stream(side);torch.cuda.synchronize(dev)
        with torch.cuda.graph(self.graph,pool=pool):
            _flags[(1,)](verifier.read,self.flags,num_warps=1)
            capture_if(self.graph,self.flags[0],self.full)
            capture_if(self.graph,self.flags[1],self.packet)
            _account[(1,)](verifier.read,self.stats,rows,num_warps=1)

    def full(self):
        self.head.fill(self.path.x[:self.rows],self.raw)

    def packet(self):
        from lighthead.sampling.kernels import scatter
        v=self.verifier;m=self.rows
        self.raw.fill_(-torch.inf)
        scatter[(tr.cdiv(v.c,128),m)](v.keys[:m],v.raw[:m],self.raw,v.n,v.c,128,num_warps=4)

    def replay(self):
        self.graph.replay()
        self.bucket.replay()

    def qualify(self,x,reference):
        v=self.verifier;m=self.rows
        self.path.x[:m].copy_(x)
        v.spec_actual_m.fill_(m)
        v.spec_k.fill_(v.spec_max_k);v.spec_p.fill_(.95);v.spec_temperature.fill_(.6)
        v.spec_next_draft.fill_(-1)
        v.spec_next_draft[:m].copy_(reference.argmax(1));v.spec_next_draft[:m:2].fill_(-1)
        args=(v.spec_k[:m],v.spec_p[:m],v.spec_temperature[:m])
        # Eager reference temporaries NEVER belong to a captured graph.
        native=filter_dense(reference,*args)
        a,t=native_filtered_row_results(native,v.spec_temperature[:m],
            v.spec_next_draft[:m],v.spec_seeds[:m],v.spec_positions[:m],v.fp64)
        v.spec_accept[:m].fill_(False);v.spec_token[:m].fill_(-17)
        v.read[0].fill_(1);v.read[1].fill_(m);v.read[2].zero_()
        self.replay()
        if not torch.equal(v.spec_token[:m],torch.full_like(t,-17)):return 'fast branch overwrote tokens'
        if bool(v.spec_accept[:m].any().item()):return 'fast branch overwrote acceptance'
        v.read[0].zero_();self.replay()
        if bits_bad(self.raw,reference):return 'actual-M full projection bits'
        if not torch.equal(self.bucket.filtered[:m].view(torch.int32),native.view(torch.int32)):
            return 'padded native filter bits (full)'
        if not torch.equal(v.spec_accept[:m],a) or not torch.equal(v.spec_token[:m][~a],t[~a]):
            return 'full native rejection mismatch'
        # A complete top-k superset in the original vocabulary layout.
        values,keys=reference.topk(min(v.c,v.n),dim=1)
        v.keys[:m].fill_(v.n);v.raw[:m].fill_(-torch.inf)
        v.keys[:m,:keys.shape[1]].copy_(keys);v.raw[:m,:values.shape[1]].copy_(values)
        v.read[0].fill_(2);self.replay()
        if not torch.equal(self.bucket.filtered[:m].view(torch.int32),native.view(torch.int32)):
            return 'padded native filter bits (packet)'
        if not torch.equal(v.spec_accept[:m],a) or not torch.equal(v.spec_token[:m][~a],t[~a]):
            return 'sparse native rejection mismatch'
        return None

    def qualify_sampler_ties(self):
        """Verify shape-dependent native cutoff ties and top-p behavior."""
        v=self.verifier;m=self.rows;k=v.spec_max_k;n=v.n
        if not 2<=k<n-8:return None
        v.spec_actual_m.fill_(m)
        v.spec_k.fill_(k);v.spec_p.fill_(.95);v.spec_temperature.fill_(.6)
        self.raw.fill_(-12.)
        self.raw[:,:k-2].fill_(3.)
        self.raw[:,k-2:k+4].fill_(2.)
        self.raw[:,n//2:n//2+3].fill_(2.)
        self.raw[:,-1].fill_(2.)
        v.spec_next_draft.fill_(-1);v.spec_next_draft[:m:2].fill_(n-1)
        expected=filter_dense(self.raw,v.spec_k[:m],v.spec_p[:m],v.spec_temperature[:m])
        a,t=native_filtered_row_results(expected,v.spec_temperature[:m],
            v.spec_next_draft[:m],v.spec_seeds[:m],v.spec_positions[:m],v.fp64)
        v.read[0].zero_()
        self.bucket.replay()
        if not torch.equal(self.bucket.filtered[:m].view(torch.int32),expected.view(torch.int32)):
            return 'padded native cutoff-tie filter bits'
        if not torch.equal(v.spec_accept[:m],a) or not torch.equal(v.spec_token[:m][~a],t[~a]):
            return 'padded native cutoff-tie rejection mismatch'
        return None


def build_spec_device_fallbacks(weight,rank,group,dispatch,paths,verifiers,eligible,
                                full_projection,agree):
    dev=weight.device
    before=torch.cuda.memory_allocated(dev);reserved=torch.cuda.memory_reserved(dev)
    peer=raw=filtered=stats=None;issue=None
    shapes=sorted(m for m in eligible if m in dispatch and dispatch[m] in verifiers)
    if not shapes:return {},None
    qs=sorted({dispatch[m] for m in shapes},reverse=True)
    qmax=max(qs);stride=weight.shape[0]
    try:
        peer=torch.empty_like(weight)
        raw=torch.empty((qmax,2*stride),device=dev,dtype=weight.dtype)
        filtered=torch.empty((qmax,2*stride),device=dev,dtype=torch.float32)
        stats=torch.zeros(6,device=dev,dtype=torch.int64)
    except RuntimeError as exc:issue=str(exc)
    if agree(all(z is not None for z in (peer,raw,filtered,stats)),dev)!=2:
        print(f'[LightHead] TP2 spec device fallback rank={rank} unavailable: {issue or "peer allocation failed"}',flush=True)
        return {},None
    head=ReplicatedHead(weight,rank,group,peer)
    projection_pool=torch.cuda.graph_pool_handle();sampler_pool=torch.cuda.graph_pool_handle()
    # Largest bucket first: reserve the native filter cache once at its
    # largest shape rather than retaining a succession of growing buffers.
    buckets={}
    for q in qs:
        sampler=None;problem=None
        try:sampler=SpecBucketSampler(verifiers[q],raw,filtered,sampler_pool)
        except Exception as exc:problem=str(exc)
        if agree(sampler is not None,dev)==2:buckets[q]=sampler
        else:
            print(f'[LightHead] TP2 spec device fallback rank={rank} bucket Q={q} unavailable: {problem or "peer failed"}',flush=True)
            del sampler
    print(f'[LightHead] TP2 spec device sampler rank={rank} Q={sorted(buckets)} allocated_delta={max(0,torch.cuda.memory_allocated(dev)-before)} reserved_delta={max(0,torch.cuda.memory_reserved(dev)-reserved)}',flush=True)
    out={}
    for m in shapes:
        q=dispatch[m];v=verifiers[q]
        if q not in buckets:continue
        gen=torch.Generator(device=dev).manual_seed(62917+m)
        probes=(torch.randn((m,weight.shape[1]),device=dev,dtype=weight.dtype,generator=gen)*.125,
                torch.randn((m,weight.shape[1]),device=dev,dtype=weight.dtype,generator=gen))
        refs=tuple(full_projection(x) for x in probes)
        recovery=None;issue=None
        try:
            for x,ref in zip(probes,refs):
                if ref is None or ref.shape!=(m,raw.shape[1]) or ref.dtype!=raw.dtype:
                    issue='actual-M projection shape/dtype';break
                if bits_bad(ref,head.project(x)):
                    issue='actual-M replicated projection bits';break
            if issue is None:
                recovery=SpecDeviceFallback(head,paths[q],v,m,raw,stats,buckets[q],projection_pool)
                for x,ref in zip(probes,refs):
                    issue=recovery.qualify(x,ref)
                    if issue is not None:break
                if issue is None:issue=recovery.qualify_sampler_ties()
        except Exception as exc:issue=str(exc)
        if agree(recovery is not None and issue is None,dev)==2:out[m]=recovery
        else:
            print(f'[LightHead] TP2 spec device fallback rank={rank} M={m} Q={q} unavailable: {issue or "peer failed qualification"}',flush=True)
            del recovery
    stats.zero_()
    torch.cuda.synchronize(dev)
    # Release eager qualification temporaries; live graph pools remain owned.
    del buckets
    torch.cuda.empty_cache()
    free,total=torch.cuda.mem_get_info(dev)
    print(f'[LightHead] TP2 spec device memory rank={rank} free_bytes={free} total_bytes={total}',flush=True)
    print(f'[LightHead] TP2 spec device fallback rank={rank} ready M={sorted(out)} extra_allocated_bytes={max(0,torch.cuda.memory_allocated(dev)-before)} extra_reserved_bytes={max(0,torch.cuda.memory_reserved(dev)-reserved)} peer_weight_bytes={weight.numel()*weight.element_size() if out else 0} sampler_buckets={sorted({p.verifier.m for p in out.values()})}',flush=True)
    return (out,stats) if out else ({},None)
