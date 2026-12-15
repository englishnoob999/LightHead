"""Limit argmax-preserving projections to vLLM consumers that only need argmax."""
from contextlib import contextmanager
from contextvars import ContextVar
import os
from threading import get_ident


def draft_enabled(spec):
    return (
        spec is not None
        and os.getenv("LIGHTHEAD_SPEC_DRAFT") == "1"
        and spec.method in ("draft_model", "eagle3")
        and spec.draft_sample_method == "greedy"
        and not spec.use_local_argmax_reduction
    )


def row_fallback_enabled():
    return os.getenv("LIGHTHEAD_ROW_FALLBACK") == "1"


def valid_draft_targets(targets, draft_vocab, target_vocab):
    return (
        len(targets) == draft_vocab
        and len(set(targets)) == draft_vocab
        and all(0 <= token < min(target_vocab, 2147483647) for token in targets)
    )


def verification_allowed(runner, sampler, batch, grammar_output, rows, paths, *, target_vocab=None):
    if (
        batch.num_reqs == 0
        or rows not in paths
        or grammar_output is not None
        or runner.batch_sharder is not None
        or batch.logits_indices.numel() != rows
        or batch.num_reqs + batch.num_draft_tokens != rows
        or sampler.compute_nans
        or sampler.return_sampling_mask
        or sampler.trace_replay_state is not None
        or runner.rejection_sampler.watermark_key is not None
    ):
        return False
    if batch.num_draft_tokens:
        draft_logits = runner.speculator.draft_logits
        # vLLM limits the target vocabulary to the cache width when it is smaller.
        if draft_logits is not None and draft_logits.values.shape[-1] < (
            paths[rows].n if target_vocab is None else target_vocab
        ):
            return False
    indices = batch.idx_mapping_np
    if len(indices) != batch.num_reqs or any(int(i) < 0 for i in indices):
        return False
    states = sampler.sampling_states
    if batch.num_draft_tokens == 0:
        # Ordinary sampling applies top-k/top-p independently of the
        # logits-processing flag, including when requests are greedy.
        if (states.top_p.np[indices] != 1.0).any() or (
            states.top_k.np[indices] != states.vocab_size
        ).any():
            return False
    return (
        not sampler.needs_logits_processing[indices].any()
        and not sampler.may_mask_logits[indices].any()
        and sampler.get_logprobs_dims(indices) is None
        and (states.temperature.np[indices] == 0.0).all()
    )


class GreedyProjection:
    def __init__(self, paths, scratch, counts, role):
        self.paths = paths
        self.scratch = scratch
        self.counts = counts
        self.role = role
        self.owner = None
        self.in_sample = ContextVar("lighthead_speculative_sample", default=False)

    def project(self, hidden_states):
        import torch

        if hidden_states.ndim != 2 or not hidden_states.is_cuda:
            return None
        path = self.paths.get(hidden_states.shape[0])
        if (
            path is None
            or hidden_states.shape != path.x.shape
            or hidden_states.dtype != path.x.dtype
            or hidden_states.device != path.x.device
        ):
            return None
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
                return None
            path.x.copy_(hidden_states)
            path.graph.replay()
        key = f"lighthead_speculative_{self.role}_m{path.m}_attempted"
        self.counts[key] += 1
        if self.role == "target":
            return path.target_tokens
        if self.role == "draft" and self.counts[key] == 1:
            print(f"[LightHead] TP1 speculative draft replay M={path.m}", flush=True)
        return path.draft_tokens if path.draft_targets is not None else path.y

    @contextmanager
    def for_sample(self):
        token = self.in_sample.set(True)
        try:
            yield
        finally:
            self.in_sample.reset(token)
