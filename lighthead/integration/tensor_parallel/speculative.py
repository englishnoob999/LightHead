"""Expose the TP2 greedy winner to the original vLLM sampler."""
from lighthead.integration.vllm.speculative import GreedyProjection


def target_supported(runner, spec, rejection_sampler_type):
    return (spec is not None and spec.rejection_sample_method == 'standard'
            and not spec.enable_adaptive_verification
            and type(runner.rejection_sampler) is rejection_sampler_type
            and runner.batch_sharder is None)


def merge_winners(packet, vocab):
    """Return global token IDs, or None to tell both ranks to use stock."""
    import torch

    if packet.ndim != 2 or packet.shape[1] != 2 or packet.dtype != torch.int64:
        raise ValueError('invalid TP2 winner packet')
    ids = packet >> 16
    values = (packet & 65535).to(torch.int16).view(torch.float16)
    left, right = ids.unbind(dim=1)
    valid = (left >= 0) & (left < vocab // 2) & (right >= vocab // 2) & (right < vocab)
    if not bool((valid & torch.isfinite(values).all(dim=1)).all().item()):
        return None
    # The first shard contains the smaller token IDs, including on signed-zero ties.
    return torch.where(values[:, 0] >= values[:, 1], left, right)


class DistributedGreedyProjection(GreedyProjection):
    def __init__(self, paths, scratch, counts, gather, vocab, speculator):
        super().__init__(paths, scratch, counts, 'target')
        self.gather = gather
        self.vocab = vocab
        self.speculator = speculator

    def project(self, hidden_states):
        import torch

        # The unsharded runner selects this scope using the replicated row count
        # and sampler state. A local failure still sends a packet on both ranks.
        path = self.paths[hidden_states.shape[0]]
        if (getattr(self.speculator, 'draft_logits', None) is None
                and hidden_states.shape == path.x.shape and hidden_states.dtype == path.x.dtype
                and hidden_states.device == path.x.device
                and (self.scratch is None or self.scratch.admits(torch.cuda.current_stream(path.x.device)))):
            packet = path.run(hidden_states)
        else:
            packet = path.x.new_full((path.m, 1), -1, dtype=torch.int64)

        token = merge_winners(self.gather(packet, dim=-1), self.vocab)
        if token is None:
            self.counts['spec_target_fallback'] += 1
            return None
        self.counts['spec_target_accelerated'] += 1
        if self.counts['spec_target_accelerated'] == 1 and path.rank == 0:
            print(f'[LightHead] TP2 speculative target accelerated M={path.m}', flush=True)
        # For this guarded path vLLM only observes argmax. It still handles the
        # draft comparison, first rejection, bonus token and prefill masking.
        logits = hidden_states.new_full((path.m, self.vocab), -torch.inf)
        return logits.scatter_(1, token[:, None], 0.0)
