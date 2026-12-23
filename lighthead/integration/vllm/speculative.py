"""Limit argmax-preserving projections to vLLM consumers that only need argmax."""
from contextlib import contextmanager
from contextvars import ContextVar
import os
import inspect
from threading import get_ident


def draft_enabled(spec):
    return (
        spec is not None
        and os.getenv("LIGHTHEAD_SPEC_DRAFT") == "1"
        and getattr(spec,'method',None) in ("draft_model", "eagle3")
        and getattr(spec,'draft_sample_method',None) == "greedy"
        and getattr(spec,'use_local_argmax_reduction',True) is False
    )


def target_configuration_issue(runner,spec,rejection_sampler_type):
    if spec is None:return 'no speculative configuration'
    if getattr(spec,'rejection_sample_method',None)!='standard':return 'requires standard rejection sampling'
    if getattr(spec,'enable_adaptive_verification',True):return 'adaptive verification unsupported'
    if type(getattr(runner,'rejection_sampler',None)) is not rejection_sampler_type:return 'unsupported rejection sampler class'
    if not hasattr(runner,'batch_sharder') or runner.batch_sharder is not None:return 'sampler batch sharding active or unavailable'
    return None


def speculative_api_issue():
    """Check the actual APIs the greedy token-only adapter calls."""
    try:
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled,RejectionSampler
        from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
        from vllm.v1.worker.gpu.sample.output import SamplerOutput
        # Argument names in gather_draft_sampled may differ from batch fields;
        # validate positional binding as the call site does.
        inspect.signature(gather_draft_sampled).bind(*([None]*6))
        inspect.signature(RejectionSampler.__call__).bind(None,None,None,None)
        inspect.signature(get_num_sampled_and_rejected).bind(*([None]*5))
        inspect.signature(SamplerOutput).bind(sampled_token_ids=None,logprobs_tensors=None,num_nans=None,
                                              num_sampled=None,num_rejected=None,sampling_mask_tensors=None)
    except (ImportError,AttributeError,TypeError,ValueError) as e:
        return 'speculative API incompatible: '+str(e)
    return None


def draft_configuration_issue(drafter,expected_type):
    if type(drafter) is not expected_type:return 'unsupported drafter class '+type(drafter).__name__
    for name,expected,reason in (
            ('draft_logits',None,'probabilistic draft logits cache active'),
            ('draft_watermarker',None,'draft watermarking active'),
            ('use_local_argmax_reduction',False,'local argmax reduction active'),
            ('acceptance_estimator',None,'draft acceptance estimator active')):
        if not hasattr(drafter,name):return f'draft API missing {name}'
        if getattr(drafter,name) is not expected:return reason
    try:
        params=tuple(inspect.signature(drafter.sample_draft).parameters)
        expected=('hidden_states','sample_src_positions','idx_mapping','temperature','seeds','draft_step','draft_logits','spec_step_idx','num_steps')
        if params!=expected:return 'draft sample API changed: '+str(params)
        propose=inspect.signature(drafter.propose)
        if not {'dummy_run','is_profile'}<=set(propose.parameters):return 'draft propose API changed'
    except (AttributeError,TypeError,ValueError) as e:
        return 'draft API incompatible: '+str(e)
    return None


def row_fallback_enabled():
    return os.getenv("LIGHTHEAD_ROW_FALLBACK") == "1"


def valid_draft_targets(targets, draft_vocab, target_vocab):
    return (
        len(targets) == draft_vocab
        and len(set(targets)) == draft_vocab
        and all(0 <= token < min(target_vocab, 2147483647) for token in targets)
    )


def verification_issue(runner,sampler,batch,grammar_output,rows,paths,*,target_vocab=None):
    if batch.num_reqs==0:return 'empty batch'
    if rows not in paths:return 'unqualified M'
    if grammar_output is not None:return 'grammar mask'
    if runner.batch_sharder is not None:return 'sampler batch sharding'
    if batch.logits_indices.numel()!=rows or batch.num_reqs+batch.num_draft_tokens!=rows:return 'logits row geometry'
    if sampler.compute_nans or sampler.return_sampling_mask or sampler.trace_replay_state is not None:return 'additional sampler outputs'
    if runner.rejection_sampler.watermark_key is not None:return 'watermark'
    if batch.num_draft_tokens:
        draft_logits=runner.speculator.draft_logits
        if draft_logits is not None and draft_logits.values.shape[-1]<(paths[rows].n if target_vocab is None else target_vocab):
            return 'draft cache vocabulary'
    indices=batch.idx_mapping_np
    if len(indices)!=batch.num_reqs or any(int(i)<0 for i in indices):return 'request index mapping'
    states=sampler.sampling_states
    if batch.num_draft_tokens==0:
        if (states.top_p.np[indices]!=1.0).any() or (states.top_k.np[indices]!=states.vocab_size).any():return 'ordinary top-k/top-p'
    if sampler.needs_logits_processing[indices].any() or sampler.may_mask_logits[indices].any():return 'logits processing or mask'
    if sampler.get_logprobs_dims(indices) is not None:return 'logprobs requested'
    if not (states.temperature.np[indices]==0.0).all():return 'non-greedy target'
    return None


def verification_allowed(runner,sampler,batch,grammar_output,rows,paths,*,target_vocab=None):
    return verification_issue(runner,sampler,batch,grammar_output,rows,paths,target_vocab=target_vocab) is None


def log_spec_bypass(counts,role,rows,reason,*,prefix='TP1'):
    key=f'lighthead_speculative_{role}_m{rows}_bypass:{reason}'
    counts[key]=counts.get(key,0)+1
    count_key=f'lighthead_speculative_{role}_bypass_rows'
    counts[count_key]=counts.get(count_key,0)+rows
    # First occurrence per reason/M is enough to diagnose an unavailable route.
    if counts[key]==1:
        print(f'[LightHead] {prefix} speculative {role} bypass M={rows}: {reason}',flush=True)


class GreedyProjection:
    def __init__(self, paths, scratch, counts, role):
        self.paths = paths
        self.scratch = scratch
        self.counts = counts
        self.role = role
        self.owner = None
        self.route_snapshots={}
        self.in_sample = ContextVar("lighthead_speculative_sample", default=False)

    def bypass(self,rows,reason):
        log_spec_bypass(self.counts,self.role,rows,reason)

    def _poll_routes(self):
        for m,(buffer,event,pending) in list(self.route_snapshots.items()):
            if pending and event.query():
                dense,sparse,partial=map(int,buffer.tolist())
                attempted=self.counts.get(f'lighthead_speculative_{self.role}_attempted_rows',0)
                bypass=self.counts.get(f'lighthead_speculative_{self.role}_bypass_rows',0)
                print(f'[LightHead] TP1 speculative {self.role} M={m}: graph steps sparse={sparse} partial={partial} dense={dense}; host rows replay={attempted} bypass={bypass}',flush=True)
                self.route_snapshots[m]=(buffer,event,False)

    def _snapshot_route(self,path):
        # One asynchronous D2H snapshot after the first replay and then once
        # per 128 replays per shape; never synchronize the sampling hot path.
        import torch
        self._poll_routes()
        m=path.m
        replay_count=self.counts[f'lighthead_speculative_{self.role}_m{m}_attempted']
        if replay_count!=1 and replay_count%128:return
        if m not in self.route_snapshots:
            self.route_snapshots[m]=(torch.empty(3,dtype=torch.int64,pin_memory=True),torch.cuda.Event(),False)
        buffer,event,pending=self.route_snapshots[m]
        if not pending:
            buffer.copy_(path.route_counts[:3],non_blocking=True)
            event.record()
            self.route_snapshots[m]=(buffer,event,True)

    def project(self, hidden_states):
        import torch

        rows=hidden_states.shape[0] if hidden_states.ndim else 0
        if hidden_states.ndim != 2 or not hidden_states.is_cuda:
            self.bypass(rows,'hidden state contract');return None
        path = self.paths.get(rows)
        if path is None:
            self.bypass(rows,'unqualified M');return None
        if (hidden_states.shape != path.x.shape or hidden_states.dtype != path.x.dtype
                or hidden_states.device != path.x.device):
            self.bypass(rows,'tensor contract');return None
        with torch.cuda.device(hidden_states.device):
            if torch.cuda.is_current_stream_capturing():
                return None
            stream = torch.cuda.current_stream()
            owner = (get_ident(), stream.cuda_stream)
            if self.owner is None:
                self.owner = owner
            if self.owner != owner or (
                self.scratch is not None and not self.scratch.admits(stream)
            ):
                self.bypass(rows,'workspace stream');return None
            path.x.copy_(hidden_states)
            path.graph.replay()
            key = f"lighthead_speculative_{self.role}_m{path.m}_attempted"
            self.counts[key] = self.counts.get(key,0)+1
            total=f'lighthead_speculative_{self.role}_attempted_rows'
            self.counts[total]=self.counts.get(total,0)+rows
            if self.counts[key] == 1:
                print(f"[LightHead] TP1 speculative {self.role} replay M={path.m}", flush=True)
            self._snapshot_route(path)
        if self.role == "target":
            return path.target_tokens
        return path.draft_tokens if path.draft_targets is not None else path.y

    @contextmanager
    def for_sample(self):
        token = self.in_sample.set(True)
        try:
            yield
        finally:
            self.in_sample.reset(token)
