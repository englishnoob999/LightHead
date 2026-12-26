"""Limit argmax-preserving projections to vLLM consumers that only need argmax."""
from contextlib import contextmanager
from contextvars import ContextVar
import os
import inspect
from threading import get_ident
from lighthead.integration.shape_policy import dispatch_shapes


def draft_enabled(spec, *, tp=1):
    return (
        spec is not None
        and os.getenv("LIGHTHEAD_SPEC_DRAFT","1" if tp==2 else "0") == "1"
        and getattr(spec,'method',None) in ("draft_model", "eagle3")
        and getattr(spec,'draft_sample_method',None) == "greedy"
        and getattr(spec,'use_local_argmax_reduction',True) is False
    )


MTP_METHODS=("mtp","qwen3_5_mtp","qwen4_exp_mtp")


def experimental_mtp_target(spec):
    """Explicit opt-in for a native greedy MTP proposer; never hook its draft."""
    return bool(spec is not None and os.getenv("LIGHTHEAD_EXPERIMENTAL_MTP_TARGET")=="1"
                and getattr(spec,"method",None) in MTP_METHODS
                and getattr(spec,"draft_sample_method",None)=="greedy"
                and getattr(spec,"rejection_sample_method",None)=="standard"
                and not getattr(spec,"enable_adaptive_verification",True))


def bf16_mtp_target_enabled(spec, dtype, *, tp, performance):
    from .spec_sampling import target_sampling_enabled
    return bool(performance and tp in (1,2) and str(dtype) in ('bfloat16','torch.bfloat16')
                and experimental_mtp_target(spec) and target_sampling_enabled())


def target_configuration_issue(runner,spec,rejection_sampler_type):
    if spec is None:return 'no speculative configuration'
    if getattr(spec,'method',None) in MTP_METHODS:
        if not experimental_mtp_target(spec):return 'MTP target requires experimental opt-in, greedy draft and standard verification'
        proposer=getattr(runner,'speculator',None)
        if not hasattr(proposer,'draft_logits') or proposer.draft_logits is not None:
            return 'MTP proposer does not expose native one-hot draft contract'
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


def qualify_speculative_dispatch(paths, *, padding=False, probe=None):
    """Prefer exact M. Admit a larger capture only after an actual-M check.

    Performance-mode cross-M equivalence is empirical, not a proof that all
    native GEMM reduction orders agree for arbitrary inputs. A failed check
    does not disable any exact path. No extra CUDA graphs are allocated.
    """
    plan = dispatch_shapes(paths, padding=padding)
    if padding and probe is None:
        raise ValueError('speculative padding requires actual-M qualification')
    return {m: q for m, q in plan.items() if m == q or probe(m, paths[q])}


def stage_speculative_input(destination, hidden_states):
    """Replicate one real row into the suffix; zero rows create vocab-wide ties."""
    rows = hidden_states.shape[0]
    if rows == destination.shape[0]:
        destination.copy_(hidden_states)
    else:
        destination[:rows].copy_(hidden_states)
        destination[rows:].copy_(hidden_states[:1].expand_as(destination[rows:]))


def padded_projection_matches(stock_projection, real, padded):
    """Check bitwise dense logits, not merely matching sampled winners."""
    import torch
    a = stock_projection(real)
    b = stock_projection(padded)
    if a is None or b is None:return False
    b = b[:real.shape[0]]
    return (a.shape == b.shape and a.dtype == b.dtype and torch.equal(
        a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)))


def qualify_tp1_padding(paths, stock_projection, *, role, stock_draft_tokens=None,
                        padding=False, failures=None):
    """Check actual-M support, native filtering and forced/normal graph outputs.

    Finite-k stochastic routing only requires equality of raw retained
    top-k values (including all cutoff ties) and the installed native
    filtered result. Do not reject on irrelevant below-cutoff differences.
    All other projections retain the original dense bitwise precheck.
    """
    import torch
    failures={} if failures is None else failures

    def fail(rows,path,reason):
        failures.setdefault(reason,[]).append((rows,path.m))
        return False

    def probe(rows, path):
        gen = torch.Generator(device=path.x.device).manual_seed(27139 + rows)
        stochastic=role=='target_sampling'
        compact=bool(stochastic and getattr(path,'spec_compact',False))
        for scale in (.125, 1.0):
            real = torch.randn((rows, path.x.shape[1]), device=path.x.device,
                               dtype=path.x.dtype, generator=gen) * scale
            stage_speculative_input(path.x, real)
            stock=stock_projection(real)
            if stochastic:
                from lighthead.native.lt_backend.spec_sampling import topk_equivalent,validate_sampling_projection
                padded=stock_projection(path.x)[:rows].contiguous()
                if not topk_equivalent(stock,padded,path.spec_max_k):
                    return fail(rows,path,'native top-k values or cutoff ties')
                if not validate_sampling_projection(stock,padded,path.spec_max_k,support_only=True):
                    return fail(rows,path,'native filtered distribution')
            elif not padded_projection_matches(stock_projection, real, path.x):
                return fail(rows,path,'native raw bits')
            saved_draft=None
            if stock_draft_tokens is not None:
                expected = stock_draft_tokens(real)
                output = lambda: path.draft_tokens[:rows]
            elif role == 'target':
                expected = stock.argmax(dim=1, keepdim=True).expand(-1,3)
                output = lambda: path.target_tokens[:rows]
            else:
                expected = stock.argmax(dim=1)
                if compact:
                    from lighthead.native.lt_backend.spec_compact_path import materialize,results_issue
                    output=lambda:materialize(path)[:rows].argmax(dim=1)
                    # Explicitly exercise acceptance and correction/bonus with
                    # the same staged synthetic metadata as actual-M reference.
                    saved_draft=path.spec_next_draft.clone()
                    path.spec_next_draft[:rows].copy_(expected)
                    path.spec_next_draft[:rows:3]=-1
                    path.spec_next_draft[rows:]=-1
                else:output = lambda: path.y[:rows].argmax(dim=1)
            try:
                if getattr(path,'spec_rowwise',False):path.spec_actual_m.fill_(rows)
                path.force.fill_(True)
                path.graph.replay()
                if int(path.route.item()) != 0 or not torch.equal(output(), expected):
                    return fail(rows,path,'forced fallback winner or route')
                if stochastic:
                    actual=(materialize(path) if compact else path.y)[:rows].contiguous()
                    if not validate_sampling_projection(stock,actual,path.spec_max_k,support_only=True):
                        return fail(rows,path,'forced fallback filtered distribution')
                    if compact and (issue:=results_issue(path,stock)) is not None:
                        return fail(rows,path,'forced '+issue)
                path.force.zero_()
                path.graph.replay()
                if not torch.equal(output(), expected):
                    return fail(rows,path,'normal winner')
                if stochastic:
                    actual=(materialize(path) if compact else path.y)[:rows].contiguous()
                    if not validate_sampling_projection(stock,actual,path.spec_max_k,support_only=True):
                        return fail(rows,path,'normal filtered distribution')
                    if compact and (issue:=results_issue(path,stock)) is not None:
                        return fail(rows,path,'normal '+issue)
            finally:
                path.force.zero_()
                if getattr(path,'spec_rowwise',False):path.spec_actual_m.fill_(path.m)
                if saved_draft is not None:path.spec_next_draft.copy_(saved_draft)
        return True
    plan = qualify_speculative_dispatch(paths, padding=padding, probe=probe)
    if padding:
        for path in paths.values():
            path.reset_stats()
        if failures:
            summary={reason:len(shapes) for reason,shapes in failures.items()}
            print(f'[LightHead] TP1 speculative {role} padding rejected counts={summary}; M:Q by reason={failures}',flush=True)
    return plan


def verification_issue(runner,sampler,batch,grammar_output,rows,paths,*,target_vocab=None,dispatch=None,sampling_k=None):
    if batch.num_reqs==0:return 'empty batch'
    bucket=rows if dispatch is None else dispatch.get(rows)
    if bucket not in paths:return 'unqualified M'
    if grammar_output is not None:return 'grammar mask'
    if runner.batch_sharder is not None:return 'sampler batch sharding'
    if batch.logits_indices.numel()!=rows or batch.num_reqs+batch.num_draft_tokens!=rows:return 'logits row geometry'
    if sampler.compute_nans or sampler.return_sampling_mask or sampler.trace_replay_state is not None:return 'additional sampler outputs'
    if runner.rejection_sampler.watermark_key is not None:return 'watermark'
    if batch.num_draft_tokens:
        draft_logits=runner.speculator.draft_logits
        if draft_logits is not None and draft_logits.values.shape[-1]<(paths[bucket].n if target_vocab is None else target_vocab):
            return 'draft cache vocabulary'
    indices=batch.idx_mapping_np
    if len(indices)!=batch.num_reqs or any(int(i)<0 for i in indices):return 'request index mapping'
    if sampler.get_logprobs_dims(indices) is not None:return 'logprobs requested'
    if sampling_k is not None:
        from .spec_sampling import stochastic_request_issue
        return stochastic_request_issue(runner,sampler,batch,sampling_k,allow_no_draft=getattr(paths[bucket],"spec_compact",False),
            bounded_temperature=str(getattr(getattr(paths[bucket],"x",None),"dtype",None))=="torch.bfloat16")
    states=sampler.sampling_states
    if batch.num_draft_tokens==0:
        if (states.top_p.np[indices]!=1.0).any() or (states.top_k.np[indices]!=states.vocab_size).any():return 'ordinary top-k/top-p'
    if sampler.needs_logits_processing[indices].any() or sampler.may_mask_logits[indices].any():return 'logits processing or mask'
    if not (states.temperature.np[indices]==0.0).all():return 'non-greedy target'
    return None


def verification_allowed(runner,sampler,batch,grammar_output,rows,paths,*,target_vocab=None,dispatch=None):
    return verification_issue(runner,sampler,batch,grammar_output,rows,paths,target_vocab=target_vocab,dispatch=dispatch) is None


def log_spec_bypass(counts,role,rows,reason,*,prefix='TP1'):
    key=f'lighthead_speculative_{role}_m{rows}_bypass:{reason}'
    counts[key]=counts.get(key,0)+1
    count_key=f'lighthead_speculative_{role}_bypass_rows'
    counts[count_key]=counts.get(count_key,0)+rows
    # First occurrence per reason/M is enough to diagnose an unavailable route.
    if counts[key]==1:
        print(f'[LightHead] {prefix} speculative {role} bypass M={rows}: {reason}',flush=True)


class GreedyProjection:
    def __init__(self, paths, scratch, counts, role, *, dispatch=None):
        self.paths = paths
        self.dispatch = dispatch_shapes(paths) if dispatch is None else dispatch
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
                values=list(map(int,buffer.tolist()))
                dense,sparse,partial=values[:3]
                resolved=''
                if len(values)>=7:
                    if self.role=='target_sampling':
                        certified,rescued,full_rows,computed=values[3:7]
                        resolved=f'; graph rows certified={certified} dense_rescue={rescued} full_fallback={full_rows} dense_computed={computed}'
                        if len(values)>7:resolved+=f' direct={values[7]}'
                        if len(values)>8:resolved+=f' sampler_rescue={values[8]}'
                    else:
                        early,direct,native,dense_rows=values[3:7]
                        resolved=f'; graph rows interval={early} direct={direct} native_rescue={native} dense={dense_rows}'
                        if len(values)>=11:
                            attempts,attempted_rows,rescued,full_steps=values[7:11]
                            resolved+=f' small_steps={attempts} small_attempted={attempted_rows} small_rescued={rescued} full_dense_rows={dense_rows-rescued} full_dense_steps={full_steps}'
                attempted=self.counts.get(f'lighthead_speculative_{self.role}_attempted_rows',0)
                bypass=self.counts.get(f'lighthead_speculative_{self.role}_bypass_rows',0)
                print(f'[LightHead] TP1 speculative {self.role} M={m}: graph steps sparse={sparse} partial={partial} dense={dense}; host rows replay={attempted} bypass={bypass}{resolved}',flush=True)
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
            self.route_snapshots[m]=(torch.empty(11 if getattr(path,'draft_rescue_q',0) else 9 if getattr(path,'spec_compact',False) else 7 if (getattr(path,'greedy_direct',False) or getattr(path,'spec_rowwise',False)) else 3,dtype=torch.int64,pin_memory=True),torch.cuda.Event(),False)
        buffer,event,pending=self.route_snapshots[m]
        if not pending:
            if getattr(path,'draft_rescue_q',0):
                buffer[:7].copy_(path.route_counts[:7],non_blocking=True)
                buffer[7:11].copy_(path.draft_rescue_stats,non_blocking=True)
            elif getattr(path,'spec_compact',False):
                buffer[:7].copy_(path.route_counts[:7],non_blocking=True)
                buffer[7:8].copy_(path.spec_direct_count,non_blocking=True)
                buffer[8:9].copy_(path.spec_sampler_rescue_count,non_blocking=True)
            else:buffer.copy_(path.route_counts[:buffer.numel()],non_blocking=True)
            event.record()
            self.route_snapshots[m]=(buffer,event,True)

    def project(self, hidden_states, *, sampling=None):
        import torch

        rows=hidden_states.shape[0] if hidden_states.ndim else 0
        if hidden_states.ndim != 2 or not hidden_states.is_cuda:
            self.bypass(rows,'hidden state contract');return None
        path = self.paths.get(self.dispatch.get(rows))
        if path is None:
            self.bypass(rows,'unqualified M');return None
        if (hidden_states.shape[1:] != path.x.shape[1:] or not 0 < rows <= path.m
                or hidden_states.dtype != path.x.dtype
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
            stage_speculative_input(path.x, hidden_states)
            if getattr(path,'spec_sampling',False):
                if sampling is None:
                    self.bypass(rows,'missing stochastic request metadata');return None
                from lighthead.native.lt_backend.spec_sampling import stage_sampling
                stage_sampling(path,rows,*sampling[:4])
                if getattr(path,'spec_compact',False):
                    from lighthead.native.lt_backend.spec_compact_path import stage_extra
                    stage_extra(path,rows,sampling[0],*sampling[4:])
            path.graph.replay()
            key = f"lighthead_speculative_{self.role}_m{path.m}_attempted"
            self.counts[key] = self.counts.get(key,0)+1
            total=f'lighthead_speculative_{self.role}_attempted_rows'
            self.counts[total]=self.counts.get(total,0)+rows
            if rows != path.m:
                k=f'lighthead_speculative_{self.role}_padded_m{rows}_q{path.m}'
                self.counts[k]=self.counts.get(k,0)+1
                if self.counts[k]==1:
                    print(f'[LightHead] TP1 speculative {self.role} padded M={rows} Q={path.m}',flush=True)
            if self.counts[key] == 1:
                print(f"[LightHead] TP1 speculative {self.role} replay M={path.m}", flush=True)
            self._snapshot_route(path)
        if self.role == "target":
            return path.target_tokens[:rows]
        if getattr(path,'spec_compact',False):
            from .spec_sampling import CompactTargetOutput
            return CompactTargetOutput(path,rows)
        return (path.draft_tokens if path.draft_targets is not None else path.y)[:rows]

    @contextmanager
    def for_sample(self):
        token = self.in_sample.set(True)
        try:
            yield
        finally:
            self.in_sample.reset(token)
