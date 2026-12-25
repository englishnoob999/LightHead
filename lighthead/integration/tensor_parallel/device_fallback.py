"""Optional TP2 device-only ordinary sampler fallback.

Each rank retains the other native LM-head shard. Primary collectives stay
unconditional; only a *local* projection/filter/draw is conditionally captured
after them. Every fallback shape uses the actual request M, not graph padding.
"""
import torch
import torch.nn.functional as F
import torch.distributed as dist
import triton as tr
import triton.language as tl

from lighthead.integration.graph_runtime.conditional import capture_if
from lighthead.native.lt_backend.spec_compact_path import filter_scaled
from lighthead.native.qualification_tools.dispatch import bits_bad
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature,gumbel_sample


@tr.jit
def _needs_fallback(Read,Flag):
    tl.store(Flag,(tl.load(Read)!=1)|(tl.load(Read+1)!=0))


class ReplicatedHead:
    def __init__(self,local,rank,group,peer):
        self.local=local
        self.peer=peer
        self.weights=(local,peer) if rank==0 else (peer,local)
        # Exactly the same two broadcasts on every rank; no transient
        # full-weight all-gather and only one additional FP16 shard.
        for src in (0,1):
            dst=self.weights[src]
            dist.broadcast(dst.detach(),src=src,group=group)

    def project(self,x):
        # Do not concatenate weights and change the GEMM N geometry.
        return torch.cat(tuple(F.linear(x,w) for w in self.weights),dim=1)

    def fill(self,x,dense):
        split=self.local.shape[0]
        dense[:,:split].copy_(F.linear(x,self.weights[0]))
        dense[:,split:].copy_(F.linear(x,self.weights[1]))


class DeviceFallback:
    """One actual-M graph, even when the primary uses a padded bucket."""
    def __init__(self,head,collective,rows):
        self.head=head;self.collective=collective;self.rows=rows
        self.s=collective.sampler
        self.spec_filter_buffers={}
        self.flag=torch.empty((),device=collective.path.x.device,dtype=torch.bool)
        self.rng_mapping=self.s.mapping[:rows]
        self.token=self.s.token[:rows]
        # Use existing full-width scratch (never expose a view to the
        # scheduler). All primary/fallback replays are stream ordered.
        self.dense=self.s.filtered[:rows]
        dev=collective.path.x.device
        side=torch.cuda.Stream(device=dev);side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):self.native()
        torch.cuda.current_stream(dev).wait_stream(side);torch.cuda.synchronize(dev)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            _needs_fallback[(1,)](collective.readback,self.flag,num_warps=1)
            capture_if(self.graph,self.flag,self.native)

    def native(self):
        c=self.collective;s=self.s;m=self.rows
        self.head.fill(c.path.x[:m],self.dense)
        # Use the local staged request RNG, not the values overwritten
        # by distributed wire decode. A malformed peer cannot alter it.
        temp=s.temperature[:m]
        apply_temperature(self.dense,self.rng_mapping,temp)
        result=filter_scaled(self.dense,s.K[:m],s.P[:m],owner=self)
        tokens=gumbel_sample(result,self.rng_mapping,temp,c.seeds[:m],c.pos[:m],
            apply_temperature=False,is_drafting=False,use_fp64=s.fp64)
        self.token.copy_(tokens.reshape(-1))

    def replay(self):
        self.graph.replay()

    def qualify(self,x,reference):
        """Force both device routes; compare the actual captured native output."""
        c=self.collective;s=self.s;m=self.rows;dev=x.device
        c.path.x[:m].copy_(x)
        c.seeds[:m].copy_(torch.arange(m,device=dev,dtype=torch.int64)*12701+13)
        c.pos[:m].copy_(torch.arange(m,device=dev,dtype=torch.int64)+19)
        s.K.fill_(s.k);s.P.fill_(s.p);s.temperature.fill_(s.temp)
        if bits_bad(reference,self.head.project(x)):return 'replicated projection bits'
        logits=reference.float()
        apply_temperature(logits,self.rng_mapping,s.temperature[:m])
        filtered=filter_scaled(logits,s.K[:m],s.P[:m],owner=self)
        expected=gumbel_sample(filtered,self.rng_mapping,s.temperature[:m],c.seeds[:m],c.pos[:m],
            apply_temperature=False,is_drafting=False,use_fp64=s.fp64).reshape(-1)
        # A valid primary token must survive; invalid route executes fallback.
        self.token.fill_(-17);c.readback[0:1].fill_(1);c.readback[1:2].zero_()
        self.replay()
        if not bool((self.token==-17).all().item()):return 'fast branch overwrote token'
        for ready,route in ((1,4),(0,3)):
            c.readback[0:1].fill_(ready);c.readback[1:2].fill_(route)
            self.replay()
            if not torch.equal(self.token,expected):return 'device native token mismatch'
        return None


def build_device_fallbacks(weight,rank,group,dispatch,collectives,full_projection,agree):
    """All ranks vote on peer allocation and each actual-M graph qualification."""
    dev=weight.device
    before=torch.cuda.memory_allocated(dev);reserved_before=torch.cuda.memory_reserved(dev)
    peer=None;problem=None
    try:
        peer=torch.empty_like(weight)
    except RuntimeError as exc:problem=str(exc)
    if agree(peer is not None,dev)!=2:
        del peer
        print(f'[LightHead] TP2 device fallback rank={rank} unavailable: {problem or "peer allocation failed"}',flush=True)
        return {}
    head=ReplicatedHead(weight,rank,group,peer)
    paths={}
    for m,q in sorted(dispatch.items()):
        collective=collectives[q]
        gen=torch.Generator(device=dev).manual_seed(51917+m)
        probes=(torch.randn((m,weight.shape[1]),device=dev,dtype=weight.dtype,generator=gen)*.125,
                torch.randn((m,weight.shape[1]),device=dev,dtype=weight.dtype,generator=gen))
        # All ranks execute the original distributed projection in this same
        # loop before any rank-local qualification/capture can throw.
        refs=tuple(full_projection(x) for x in probes)
        path=None;issue=None
        try:
            for x,ref in zip(probes,refs):
                if ref is None or ref.shape!=(m,2*weight.shape[0]) or ref.dtype!=weight.dtype or bits_bad(ref,head.project(x)):
                    issue='actual-M replicated projection bits';break
            if issue is None:
                path=DeviceFallback(head,collective,m)
                for x,ref in zip(probes,refs):
                    issue=path.qualify(x,ref)
                    if issue is not None:break
        except Exception as exc:issue=str(exc)
        if agree(path is not None and issue is None,dev)==2:
            paths[m]=path
        else:
            print(f'[LightHead] TP2 device fallback rank={rank} M={m} Q={q} unavailable: {issue or "peer failed qualification"}',flush=True)
            del path
    torch.cuda.synchronize(dev)
    if not paths:
        del head,peer
        extra=0
    else:
        extra=torch.cuda.memory_allocated(dev)-before
    print(f'[LightHead] TP2 device fallback rank={rank} ready M={sorted(paths)} extra_allocated_bytes={extra} extra_reserved_bytes={max(0,torch.cuda.memory_reserved(dev)-reserved_before)} peer_weight_bytes={weight.numel()*weight.element_size() if paths else 0}',flush=True)
    return paths
