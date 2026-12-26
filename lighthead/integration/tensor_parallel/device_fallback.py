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

from lighthead.integration.graph_runtime.lifecycle import warmup_stream,capture_branches
from lighthead.native.lt_backend.spec_compact_path import filter_scaled
from lighthead.native.qualification_tools.dispatch import bits_bad
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature,gumbel_sample


@tr.jit
def _needs_fallback(Read,Flag):
    tl.store(Flag,(tl.load(Read)!=1)|(tl.load(Read+1)!=0))


class ReplicatedHead:
    def __init__(self,local,rank,group,peer,*,softcap=None,raw=None):
        self.local=local
        self.peer=peer
        self.softcap=softcap
        self.raw=raw
        self.weights=(local,peer) if rank==0 else (peer,local)
        # Exactly the same two broadcasts on every rank; no transient
        # full-weight all-gather and only one additional native 16-bit shard.
        for src in (0,1):
            dst=self.weights[src]
            dist.broadcast(dst.detach(),src=src,group=group)

    def project(self,x):
        # Do not concatenate weights and change the GEMM N geometry.
        raw=torch.cat(tuple(F.linear(x,w) for w in self.weights),dim=1)
        return self.softcap.transform(raw) if getattr(self,'softcap',None) is not None else raw

    def fill(self,x,dense,backend=None):
        split=self.local.shape[0]
        project=lambda w:backend.full_linear(x,w) if backend is not None else F.linear(x,w)
        if getattr(self,'softcap',None) is None:
            # Preserve the existing FP16 path; BF16 likewise rounds GEMM
            # output to its native dtype before copying to FP32 logits.
            dense[:,:split].copy_(project(self.weights[0]))
            dense[:,split:].copy_(project(self.weights[1]))
            return
        # One shared actual-M native-dtype scratch, reused stream-ordered.
        # Apply the same three native roundings as stock before FP32 sampling.
        # Do not apply softcap to already-promoted FP32 logits.
        raw=self.raw[:x.shape[0]]
        raw[:,:split].copy_(project(self.weights[0]))
        raw[:,split:].copy_(project(self.weights[1]))
        raw.div_(self.softcap.cap).tanh_().mul_(self.softcap.cap)
        dense.copy_(raw)


class DeviceFallback:
    """One actual-M graph, even when the primary uses a padded bucket."""
    def __init__(self,head,collective,rows,backend=None):
        self.head=head;self.collective=collective;self.rows=rows;self.backend=backend
        self.s=collective.sampler
        self.spec_filter_buffers={}
        self.flag=torch.empty((),device=collective.path.x.device,dtype=torch.bool)
        self.rng_mapping=self.s.mapping[:rows]
        self.token=self.s.token[:rows]
        # Use existing full-width scratch (never expose a view to the
        # scheduler). All primary/fallback replays are stream ordered.
        self.dense=self.s.filtered[:rows]
        dev=collective.path.x.device
        with warmup_stream(dev) as side:self.native()
        self.graph=torch.cuda.CUDAGraph()
        with capture_branches(self.graph) as if_body:
            _needs_fallback[(1,)](collective.readback,self.flag,num_warps=1)
            if_body(self.flag,self.native)

    def native(self):
        c=self.collective;s=self.s;m=self.rows
        self.head.fill(c.path.x[:m],self.dense,backend=self.backend)
        # Use the local staged request RNG, not the values overwritten
        # by distributed wire decode. A malformed peer cannot alter it.
        temp=s.temperature[:m]
        apply_temperature(self.dense,self.rng_mapping,temp)
        result=filter_scaled(self.dense,s.K[:m],s.P[:m],owner=self)
        self.native_filtered=result  # qualification view of captured filter output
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
        # Compare the actual fill implementation as well (including
        # in-place native softcap and its intermediate rounding).
        self.head.fill(c.path.x[:m],self.dense,backend=self.backend)
        if not torch.equal(self.dense.view(torch.int32),reference.float().view(torch.int32)):
            return 'actual-M fallback fill bits'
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
            if not torch.equal(self.native_filtered,filtered):return 'device native filtered logits mismatch'
            if not torch.equal(self.token,expected):return 'device native token mismatch'
        return None


def build_device_fallbacks(weight,rank,group,dispatch,collectives,full_projection,agree,*,softcap=None,full_backends=None):
    """All ranks vote on peer allocation and each actual-M graph qualification."""
    dev=weight.device
    before=torch.cuda.memory_allocated(dev);reserved_before=torch.cuda.memory_reserved(dev)
    if not dispatch:return {}
    peer=None;raw=None;problem=None
    try:
        peer=torch.empty_like(weight)
        if softcap is not None:
            raw=torch.empty((max(dispatch),2*weight.shape[0]),device=dev,dtype=weight.dtype)
    except RuntimeError as exc:problem=str(exc)
    if agree(peer is not None and problem is None,dev)!=2:
        del peer,raw
        print(f'[LightHead] TP2 device fallback rank={rank} unavailable: {problem or "peer allocation failed"}',flush=True)
        return {}
    head=ReplicatedHead(weight,rank,group,peer,softcap=softcap,raw=raw)
    paths={}
    for m,q in sorted(dispatch.items()):
        collective=collectives[q]
        gen=torch.Generator(device=dev).manual_seed(51917+m)
        probes=(torch.randn((m,weight.shape[1]),device=dev,dtype=weight.dtype,generator=gen)*.125,
                torch.randn((m,weight.shape[1]),device=dev,dtype=weight.dtype,generator=gen))
        # All ranks execute the original distributed projection in this same
        # loop before any rank-local qualification/capture can throw.
        refs=tuple(full_projection(x) for x in probes)
        issue=None
        try:
            for x,ref in zip(probes,refs):
                if ref is None or ref.shape!=(m,2*weight.shape[0]) or ref.dtype!=weight.dtype or bits_bad(ref,head.project(x)):
                    issue='actual-M replicated projection bits';break
        except Exception as exc:issue=str(exc)
        if agree(issue is None,dev)!=2:
            print(f'[LightHead] TP2 device fallback rank={rank} M={m} Q={q} unavailable: {issue or "peer reference failed"}',flush=True)
            continue
        backend=(full_backends or {}).get(m)
        if full_backends is not None:
            # Both ranks must have an exact-M local descriptor, and the peer
            # copy must independently pass the conditional full-width check.
            good=False
            if backend is not None:
                try:
                    from lighthead.native.lt_backend.native import qualify_explicit_full
                    good=qualify_explicit_full(backend,head.peer,probes)
                    if good:
                        trial=torch.empty((m,2*weight.shape[0]),device=dev,dtype=torch.float32)
                        for x,ref in zip(probes,refs):
                            head.fill(x,trial,backend=backend)
                            if not torch.equal(trial.view(torch.int32),ref.float().view(torch.int32)):
                                good=False;break
                        del trial
                except (RuntimeError,ValueError):good=False
            if agree(good,dev)!=2:backend=None
        attempts=(backend,None) if backend is not None else (None,)
        for candidate in attempts:
            path=None;issue=None
            try:
                path=DeviceFallback(head,collective,m,backend=candidate)
                for x,ref in zip(probes,refs):
                    issue=path.qualify(x,ref)
                    if issue is not None:break
            except Exception as exc:issue=str(exc)
            if agree(path is not None and issue is None,dev)==2:
                paths[m]=path
                if full_backends is not None:
                    print(f'[LightHead] TP2 explicit dense device rank={rank} M={m} backend={"lt" if candidate is not None else "torch"}',flush=True)
                break
            print(f'[LightHead] TP2 device fallback rank={rank} M={m} Q={q} backend={"lt" if candidate is not None else "torch"} unavailable: {issue or "peer failed qualification"}',flush=True)
            del path
    torch.cuda.synchronize(dev)
    if not paths:
        del head,peer,raw
        extra=0
    else:
        extra=torch.cuda.memory_allocated(dev)-before
    print(f'[LightHead] TP2 device fallback rank={rank} ready M={sorted(paths)} extra_allocated_bytes={extra} extra_reserved_bytes={max(0,torch.cuda.memory_reserved(dev)-reserved_before)} peer_weight_bytes={weight.numel()*weight.element_size() if paths else 0} dtype={weight.dtype} softcap={None if softcap is None else softcap.cap} raw_scratch_bytes={max(dispatch)*2*weight.shape[0]*weight.element_size() if paths and softcap is not None else 0}',flush=True)
    return paths
