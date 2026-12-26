"""Mapped EAGLE3 TP1 Native compact draft, independent of model names.

The original actual-M LM-head GEMM supplies the stored logits. Reduction over
only the logical vocabulary selects the lowest mapped target ID on ties.
No approximate projection, candidate screening, full target-vocabulary
expansion, score packet, host synchronization or conditional recovery graph.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from threading import get_ident


def native_mapped_draft_required(vocab, physical_rows):
    """Select Native compact when the aligned screening layout cannot apply."""
    return vocab%128!=0 or physical_rows!=vocab


NATIVE_COMPACT_BANDWIDTH_THRESHOLD_US=300.


def estimated_draft_read_saving_us(vocab,hidden,variant,bandwidth_bytes):
    """Ideal FP16/BF16 versus progressive-base weight read savings."""
    import math
    import re
    match=re.fullmatch(r'progressive_int([3-7])(?:_one_residual|_two_residuals)?',str(variant))
    if (match is None or bandwidth_bytes is None or not math.isfinite(bandwidth_bytes)
            or bandwidth_bytes<=0 or vocab<=0 or hidden<=0):
        return None
    bits=int(match[1])
    return (16-bits)/8.*vocab*hidden/bandwidth_bytes*1e6


def mapped_draft_route_policy(vocab,hidden,physical_rows,variant,bandwidth_bytes):
    """One startup decision, no model-name, M-dependent, or measured timing policy."""
    saving=estimated_draft_read_saving_us(vocab,hidden,variant,bandwidth_bytes)
    if native_mapped_draft_required(vocab,physical_rows):
        # The existing certified TP1 implementation needs an aligned logical
        # full head. This is an eligibility constraint, not a speed heuristic.
        return ('native_compact',),saving,'unaligned_screening_layout'
    if saving is not None and saving<NATIVE_COMPACT_BANDWIDTH_THRESHOLD_US:
        return ('native_compact','certified'),saving,'bandwidth_saving_below_threshold'
    return ('certified','native_compact'),saving,'bandwidth_unknown' if saving is None else 'bandwidth_saving_above_threshold'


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

    def __init__(self,x,tokens,native):
        self.x=x;self.tokens=tokens;self.native=native
        self.paths={};self.dispatch={}
        self.in_sample=ContextVar('lighthead_tp1_mapped_draft',default=False)
        self.owner=None;self.logged=set();self.ready=False
        self.steps=0;self.rows=0;self.bypass_rows=0

    @contextmanager
    def for_sample(self):
        flag=self.in_sample.set(True)
        try: yield
        finally:self.in_sample.reset(flag)

    def project(self,hidden,*,force=False):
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
                self.bypass_rows+=m;return None
        self.x[:m].copy_(hidden)
        self.native[m].replay()
        if self.ready:
            self.steps+=1;self.rows+=m
            if m not in self.logged:
                self.logged.add(m)
                print(f'[LightHead] TP1 speculative draft replay M={m} Q={m} mode=native_compact',flush=True)
            if self.steps==1 or self.steps%128==0:
                print(f'[LightHead] TP1 speculative draft mapped stats steps={self.steps} rows={self.rows} bypass={self.bypass_rows}',flush=True)
        # Like the established graph path, the consumer uses this before the
        # next draft replay; no post-graph token unpack kernel is needed.
        return self.tokens[:m]


def prepare_mapped_draft(runner,cfg,model,mc,stock,reference,targets,*,compatible):
    import torch
    from lighthead.integration.tensor_parallel.speculative_draft import DraftNative
    from lighthead.integration.vllm.contract import projection_issues
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax

    lm=model.lm_head;lp=model.logits_processor;w=lm.weight
    n=int(model.config.draft_vocab_size);d=int(model.config.hidden_size)
    vocab=int(model.config.vocab_size)
    problem=mapped_draft_layout_issue(lm,n,d)
    if problem:raise ValueError(problem)
    issues=projection_issues(model,mc.hf_config,lm,lp,shape=tuple(w.shape),vocab=n,tp=1,
        model_dtype=mc.dtype,allowed_dtypes=(torch.float16,torch.bfloat16),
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
    tokens=torch.empty((limit,),device=w.device,dtype=torch.int64)
    native={};pool=torch.cuda.graph_pool_handle()
    for m in range(1,limit+1):
        try:
            native[m]=DraftNative(x[:m],tokens[:m],targets,stock,conditional=False,pool=pool,token_only=True)
        except (ValueError,RuntimeError) as exc:
            print(f'[LightHead] TP1 mapped draft Native M={m} unavailable: {exc}',flush=True)
    projection=LocalMappedDraft(x,tokens,native)
    for m in tuple(native):
        gen=torch.Generator(device=w.device).manual_seed(27151+m)
        probes=[torch.randn((m,d),device=w.device,dtype=w.dtype,generator=gen)*scale for scale in (.125,1.)]
        probes.append(torch.zeros((m,d),device=w.device,dtype=w.dtype))
        if m==1:probes.append(torch.full((m,d),float('nan'),device=w.device,dtype=w.dtype))
        if not all(torch.equal(projection.project(z),reference(z)) for z in probes):
            native.pop(m)
            print(f'[LightHead] TP1 mapped draft Native qualification failed M={m}; Stock',flush=True)
    if not native:raise ValueError('no qualified mapped draft shape')
    torch.cuda.synchronize(w.device)
    projection.dispatch={m:m for m in native}
    projection.ready=True
    extra=max(torch.cuda.memory_allocated(w.device)-before,torch.cuda.memory_reserved(w.device)-reserved)
    if isinstance(getattr(runner,'model_memory_usage',None),(int,float)):runner.model_memory_usage+=extra
    print(f'[LightHead] TP1 speculative draft ready M={sorted(native)} (mapped padding logical={n} physical={w.shape[0]}); native compact M={sorted(native)}; missing={sorted(set(range(1,limit+1))-set(native))}',flush=True)
    return projection
