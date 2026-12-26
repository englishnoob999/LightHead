"""TP1 EAGLE3 with a physical LM-head padding suffix.

The real vocabulary defines all candidates and mapped token IDs. Humming
may pad its approximate weights independently; the recovery projection is
the original actual-M vLLM head, with the original padding and slicing.
Reuse the TP2 local certificate/native packet machinery without a collective.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from threading import get_ident


def mapped_draft_layout_issue(lm, vocab, hidden):
    """Verify a contiguous logical prefix; do not require logical N % 128."""
    w = getattr(lm, 'weight', None)
    if w is None or len(w.shape) != 2 or w.shape[1] != hidden or w.shape[0] < vocab:
        return 'invalid physical draft head shape'
    if vocab < 1 or hidden < 1 or getattr(lm, 'tp_size', None) != 1:
        return 'unsupported draft head geometry'
    physical = w.shape[0]
    si = getattr(lm, 'shard_indices', None)
    if (si is None or getattr(si, 'org_vocab_start_index', None) != 0
            or getattr(si, 'org_vocab_end_index', None) != vocab
            or getattr(si, 'num_org_vocab_padding', None) != physical-vocab
            or getattr(lm, 'num_added_embeddings', None) != 0
            or getattr(lm, 'org_vocab_size_padded', None) != physical
            or getattr(lm, 'num_embeddings_per_partition', None) != physical):
        return 'unsupported draft vocabulary padding layout'
    return None


class LocalMappedDraft:
    profile_compatible = False

    def __init__(self, x, packet, paths, dispatch, native):
        self.x=x; self.packet=packet; self.paths=paths
        self.dispatch=dispatch; self.native=native
        self.in_sample=ContextVar('lighthead_tp1_mapped_draft',default=False)
        self.owner=None; self.logged=set(); self.ready=False
        self.steps=0; self.rows=0; self.bypass_rows=0

    @contextmanager
    def for_sample(self):
        flag=self.in_sample.set(True)
        try: yield
        finally: self.in_sample.reset(flag)

    def project(self, hidden, *, force=False):
        import torch
        m=hidden.shape[0] if hidden.ndim else 0
        if (m not in self.native or hidden.ndim!=2 or hidden.shape[1]!=self.x.shape[1]
                or hidden.dtype!=self.x.dtype or hidden.device!=self.x.device):
            if self.ready:self.bypass_rows+=m
            return None
        if torch.cuda.is_current_stream_capturing():return None
        if self.ready:
            owner=(get_ident(),torch.cuda.current_stream(hidden.device).cuda_stream)
            if self.owner is None:self.owner=owner
            if self.owner!=owner:
                self.bypass_rows+=m; return None
        q=self.dispatch.get(m); p=self.paths.get(q)
        if p is not None:p.replay(hidden,force=force)
        else:
            self.x[:m].copy_(hidden)
            self.packet[:m].fill_(-1)
        self.native[m].replay()
        token=self.packet[:m]>>16
        if self.ready:
            self.steps+=1;self.rows+=m
            if m not in self.logged:
                self.logged.add(m)
                print(f'[LightHead] TP1 speculative draft replay M={m} Q={q or m} mode={"certified" if q else "native_compact"}',flush=True)
            if self.steps==1 or self.steps%128==0:
                print(f'[LightHead] TP1 speculative draft mapped stats steps={self.steps} rows={self.rows} bypass={self.bypass_rows}',flush=True)
        return token


def prepare_mapped_draft(runner,cfg,model,mc,stock,reference,targets,*,compatible):
    import torch
    from lighthead.integration.tensor_parallel.speculative_draft import DraftBucket,DraftNative
    from lighthead.integration.tensor_parallel.draft_policy import buckets
    from lighthead.integration.shape_policy import dispatch_shapes
    from lighthead.integration.vllm.contract import projection_issues
    from lighthead.integration.vllm.shard import build_shard_head
    from lighthead.integration.public_runtime import asset_for,final_norm
    from lighthead.data.checkpoint_tools.capture import digest
    from lighthead.core.metadata.memory import MetadataMemoryGuard
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax

    lm=model.lm_head; lp=model.logits_processor; w=lm.weight
    n=int(model.config.draft_vocab_size);d=int(model.config.hidden_size)
    vocab=int(model.config.vocab_size)
    problem=mapped_draft_layout_issue(lm,n,d)
    if problem:raise ValueError(problem)
    issues=projection_issues(model,mc.hf_config,lm,lp,shape=tuple(w.shape),vocab=n,tp=1,
        model_dtype=mc.dtype,allowed_dtypes=(torch.float16,),
        quant_methods=(UnquantizedEmbeddingMethod,UnquantizedLinearMethod),require_tied=False,performance=compatible)
    if issues:raise ValueError('; '.join(issues))
    tie=torch.full((4,vocab),-torch.inf,device=w.device,dtype=w.dtype)
    tie[0,1]=2.;tie[0,-1]=2.;tie[1,1]=float('nan')
    tie[2,1]=float('inf');tie[2,-1]=float('inf');tie[3].fill_(float('nan'))
    if not torch.equal(greedy_argmax(tie),torch.tensor([1,0,1,0],device=w.device,dtype=torch.int64)):
        raise ValueError('native mapped draft tie/NaN convention')
    del tie
    limit=max(cfg['batch_sizes'])
    before=torch.cuda.memory_allocated(w.device);reserved=torch.cuda.memory_reserved(w.device)
    targets=targets.contiguous()
    x=torch.zeros((limit,d),device=w.device,dtype=w.dtype)
    packet=torch.full((limit,),-1,device=w.device,dtype=torch.int64)
    paths={};head=None
    # Optional certificate uses only real rows. Native recovery retains the
    # exact physical GEMM; never use a differently-shaped sliced GEMM as Stock.
    if (n>=4096 and d>=256 and d%256==0 and cfg['variant'] in ('progressive_int5','progressive_int6','progressive_int7')
            and isinstance(lm.quant_method,(UnquantizedEmbeddingMethod,UnquantizedLinearMethod))
            and not getattr(torch.backends.cuda.matmul,'allow_fp16_accumulation',False)):
        try:
            real=w[:n];wh=digest(real)
            _,asset=asset_for(real,final_norm(model,mc.hf_config,performance=compatible),wh,cfg['asset_cache'])
            guard=MetadataMemoryGuard(w.device)
            head,_=build_shard_head(real,asset,cfg['variant'],ctas=cfg['ctas'],warps=cfg['warps'],
                pipeline=cfg['pipeline'],seed_backend=cfg['seed_backend'],memory_guard=guard)
            head.sample_k=1;head.configure_initial_norms(True)
            del asset
        except (ValueError,RuntimeError) as exc:
            print(f'[LightHead] TP1 mapped draft certificate unavailable: {exc}; trying Native compact',flush=True)
            head=None
    if head is not None:
        for q in buckets(limit):
            try:
                p=DraftBucket(head,x[:q],packet[:q],targets,vocab,cfg['seed_count'])
                p.warm();p.capture();paths[q]=p
            except (ValueError,RuntimeError) as exc:
                print(f'[LightHead] TP1 mapped draft certificate Q={q} unavailable: {exc}',flush=True)
    dispatch=dispatch_shapes(paths,padding=True);native={}
    pool=torch.cuda.graph_pool_handle()
    for m in range(1,limit+1):
        try:
            native[m]=DraftNative(x[:m],packet[:m],targets,stock,conditional=m in dispatch,pool=pool)
        except (ValueError,RuntimeError) as exc:
            dispatch.pop(m,None)
            print(f'[LightHead] TP1 mapped draft Native M={m} unavailable: {exc}',flush=True)
    projection=LocalMappedDraft(x,packet,paths,dispatch,native)
    for m in tuple(native):
        native_ok=True;cert_ok=True
        gen=torch.Generator(device=w.device).manual_seed(27151+m)
        probes=[torch.randn((m,d),device=w.device,dtype=w.dtype,generator=gen)*scale for scale in (.125,1.)]
        probes += [torch.zeros((m,d),device=w.device,dtype=w.dtype)]
        if m==1:probes.append(torch.full((m,d),float('nan'),device=w.device,dtype=w.dtype))
        for z in probes:
            ref=reference(z)
            raw=stock(z)
            if raw.shape!=(m,n) or raw.dtype!=w.dtype or not torch.equal(projection.project(z,force=True),ref):
                native_ok=False;break
            if m in dispatch:
                physical=torch.nn.functional.linear(z,w)[:,:n]
                if not torch.equal(raw.contiguous().view(torch.int16),physical.contiguous().view(torch.int16)):
                    cert_ok=False
                cert_ok &= torch.equal(projection.project(z),ref)
        if not native_ok:
            native.pop(m);dispatch.pop(m,None)
            print(f'[LightHead] TP1 mapped draft Native qualification failed M={m}; Stock',flush=True)
        elif not cert_ok:
            dispatch.pop(m,None)
            print(f'[LightHead] TP1 mapped draft certificate qualification failed M={m}; Native compact retained',flush=True)
    if not native:raise ValueError('no qualified mapped draft shape')
    for q in set(paths)-set(dispatch.values()):paths.pop(q)
    torch.cuda.synchronize(w.device)
    projection.ready=True
    extra=max(torch.cuda.memory_allocated(w.device)-before,torch.cuda.memory_reserved(w.device)-reserved)
    if isinstance(getattr(runner,'model_memory_usage',None),(int,float)):runner.model_memory_usage+=extra
    print(f'[LightHead] TP1 speculative draft ready M={sorted(native)} (mapped padding logical={n} physical={w.shape[0]}); certified M={sorted(dispatch)}; native compact M={sorted(set(native)-set(dispatch))}; missing={sorted(set(range(1,limit+1))-set(native))}',flush=True)
    return projection
