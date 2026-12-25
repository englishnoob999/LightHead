"""Device-only TP2 stochastic target recovery, with actual-M native logits.

The collective is unconditional. All recovery after packet decode is rank-local
and conditional on the GPU verifier status. A replicated peer shard provides
the full native vocabulary without another collective or a host decision.
"""
import torch
import triton as tr
import triton.language as tl
from .device_fallback import ReplicatedHead
from lighthead.integration.graph_runtime.conditional import capture_if
from lighthead.native.qualification_tools.dispatch import bits_bad
from lighthead.native.lt_backend.spec_compact_path import (
    filter_dense,native_row_results,native_filtered_row_results)


@tr.jit
def _flags(Read,Flags):
    status=tl.load(Read)
    tl.store(Flags,(status!=1)&(status!=2))
    tl.store(Flags+1,status==2)
    tl.store(Flags+2,status!=1)


@tr.jit
def _account(Read,Stats,M:tl.constexpr):
    status=tl.load(Read)
    i=tl.arange(0,8)
    direct=tl.where(status==1,tl.load(Read+1),0)
    rescue=tl.where(status==1,tl.load(Read+2),0)
    inc=tl.where(i==0,1,tl.where(i==1,M,tl.where(i==2,direct,
        tl.where(i==3,rescue,tl.where(i==4,tl.where(status==2,M,0),
        tl.where((status!=1)&(status!=2),M,0)))))).to(tl.int64)
    # All recovery graphs and diagnostic copies are stream-ordered.
    tl.store(Stats+i,tl.load(Stats+i,i<6,0)+inc,i<6)


class SpecDeviceFallback:
    """No captured output escapes except the external verifier and raw buffers.

    Different actual-M recovery graphs use a shared pool: all temporary tensors
    live only within their replay, no graph reads another graph's temporaries,
    and the runner serializes all replays on its active CUDA stream.
    """
    def __init__(self,head,path,verifier,rows,raw,stats,pool=None):
        self.head=head;self.path=path;self.verifier=verifier;self.rows=rows
        self.raw=raw[:rows];self.stats=stats
        self.spec_filter_buffers={}
        dev=raw.device
        self.flags=torch.empty(3,device=dev,dtype=torch.bool)
        self.graph=torch.cuda.CUDAGraph()
        side=torch.cuda.Stream(device=dev);side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            self.full()
            self.sample()
            self.packet()
        torch.cuda.current_stream(dev).wait_stream(side);torch.cuda.synchronize(dev)
        with torch.cuda.graph(self.graph,pool=pool):
            _flags[(1,)](verifier.read,self.flags,num_warps=1)
            capture_if(self.graph,self.flags[0],self.full)
            capture_if(self.graph,self.flags[1],self.packet)
            capture_if(self.graph,self.flags[2],self.sample)
            _account[(1,)](verifier.read,self.stats,rows,num_warps=1)

    def full(self):
        self.head.fill(self.path.x[:self.rows],self.raw)

    def packet(self):
        from lighthead.sampling.kernels import scatter
        v=self.verifier;m=self.rows
        self.raw.fill_(-torch.inf)
        scatter[(tr.cdiv(v.c,128),m)](v.keys[:m],v.raw[:m],self.raw,v.n,v.c,128,num_warps=4)

    def sample(self):
        v=self.verifier;m=self.rows
        a,t=native_row_results(self.raw,v.spec_k[:m],v.spec_p[:m],v.spec_temperature[:m],
            v.spec_next_draft[:m],v.spec_seeds[:m],v.spec_positions[:m],v.fp64,owner=self)
        v.spec_accept[:m].copy_(a);v.spec_token[:m].copy_(t)

    def replay(self):
        self.graph.replay()

    def qualify(self,x,reference):
        """Test no-op, actual-M full head and valid sparse packet recovery."""
        v=self.verifier;m=self.rows;dev=x.device
        self.path.x[:m].copy_(x)
        v.spec_actual_m.fill_(m)
        v.spec_k.fill_(v.spec_max_k);v.spec_p.fill_(.95);v.spec_temperature.fill_(.6)
        v.spec_next_draft[:m].copy_(reference.argmax(1));v.spec_next_draft[:m:2].fill_(-1)
        args=(v.spec_k[:m],v.spec_p[:m],v.spec_temperature[:m])
        native=filter_dense(reference,*args,owner=self)
        a,t=native_filtered_row_results(native,v.spec_temperature[:m],
            v.spec_next_draft[:m],v.spec_seeds[:m],v.spec_positions[:m],v.fp64)
        v.spec_accept[:m].fill_(False);v.spec_token[:m].fill_(-17)
        v.read[0].fill_(1);v.read[1].fill_(m);v.read[2].zero_()
        self.replay()
        if not torch.equal(v.spec_token[:m],torch.full_like(t,-17)):return 'fast branch overwrote tokens'
        if bool(v.spec_accept[:m].any().item()):return 'fast branch overwrote acceptance'
        v.read[0].zero_();self.replay()
        if bits_bad(self.raw,reference):return 'actual-M full projection bits'
        if not torch.equal(v.spec_accept[:m],a) or not torch.equal(v.spec_token[:m][~a],t[~a]):
            return 'full native rejection mismatch'
        # Exercise status=2 independently of the upstream compact route with
        # a valid fixed-width top-k superset at original vocabulary IDs.
        values,keys=reference.topk(min(v.c,v.n),dim=1)
        v.keys[:m].fill_(v.n);v.raw[:m].fill_(-torch.inf)
        v.keys[:m,:keys.shape[1]].copy_(keys);v.raw[:m,:values.shape[1]].copy_(values)
        v.read[0].fill_(2);self.replay()
        if not torch.equal(filter_dense(self.raw,*args,owner=self),native):
            return 'sparse native filter mismatch'
        if not torch.equal(v.spec_accept[:m],a) or not torch.equal(v.spec_token[:m][~a],t[~a]):
            return 'sparse native rejection mismatch'
        return None


def build_spec_device_fallbacks(weight,rank,group,dispatch,paths,verifiers,eligible,
                                full_projection,agree):
    """All ranks qualify the same actual-M set; memory is one peer shard plus
    shared raw scratch and an exclusive serialized fallback graph pool.
    """
    dev=weight.device
    before=torch.cuda.memory_allocated(dev);reserved=torch.cuda.memory_reserved(dev)
    peer=raw=stats=None;issue=None
    shapes=sorted(m for m in eligible if m in dispatch and dispatch[m] in verifiers)
    if not shapes:return {},None
    try:
        peer=torch.empty_like(weight)
        raw=torch.empty((max(shapes),2*weight.shape[0]),device=dev,dtype=weight.dtype)
        stats=torch.zeros(6,device=dev,dtype=torch.int64)
    except RuntimeError as exc:issue=str(exc)
    if agree(peer is not None and raw is not None and stats is not None,dev)!=2:
        print(f'[LightHead] TP2 spec device fallback rank={rank} unavailable: {issue or "peer allocation failed"}',flush=True)
        return {},None
    head=ReplicatedHead(weight,rank,group,peer)
    pool=torch.cuda.graph_pool_handle();out={}
    for m in shapes:
        q=dispatch[m];v=verifiers[q]
        gen=torch.Generator(device=dev).manual_seed(62917+m)
        probes=(torch.randn((m,weight.shape[1]),device=dev,dtype=weight.dtype,generator=gen)*.125,
                torch.randn((m,weight.shape[1]),device=dev,dtype=weight.dtype,generator=gen))
        # Both ranks must first enter all native projection collectives.
        refs=tuple(full_projection(x) for x in probes)
        recovery=None;issue=None
        try:
            for x,ref in zip(probes,refs):
                if ref is None or ref.shape!=(m,raw.shape[1]) or ref.dtype!=raw.dtype or bits_bad(ref,head.project(x)):
                    issue='actual-M replicated projection bits';break
            if issue is None:
                recovery=SpecDeviceFallback(head,paths[q],v,m,raw,stats,pool)
                for x,ref in zip(probes,refs):
                    issue=recovery.qualify(x,ref)
                    if issue is not None:break
        except Exception as exc:issue=str(exc)
        if agree(recovery is not None and issue is None,dev)==2:out[m]=recovery
        else:
            print(f'[LightHead] TP2 spec device fallback rank={rank} M={m} Q={q} unavailable: {issue or "peer failed qualification"}',flush=True)
            del recovery
    stats.zero_()
    torch.cuda.synchronize(dev)
    print(f'[LightHead] TP2 spec device fallback rank={rank} ready M={sorted(out)} extra_allocated_bytes={max(0,torch.cuda.memory_allocated(dev)-before)} extra_reserved_bytes={max(0,torch.cuda.memory_reserved(dev)-reserved)} peer_weight_bytes={weight.numel()*weight.element_size() if out else 0}',flush=True)
    return (out,stats) if out else ({},None)
