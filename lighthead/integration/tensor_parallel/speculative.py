"""Expose the distributed greedy winner to the original vLLM sampler."""
from lighthead.integration.vllm.speculative import GreedyProjection


def target_supported(runner, spec, rejection_sampler_type):
    return (spec is not None and spec.rejection_sample_method == 'standard'
            and not spec.enable_adaptive_verification
            and type(runner.rejection_sampler) is rejection_sampler_type
            and runner.batch_sharder is None)


def shard_range(vocab, padded_shard, tp, rank):
    """Original vocabulary rows in a uniform padded physical partition."""
    if not (1 <= tp and 0 <= rank < tp and padded_shard > 0
            and (tp - 1) * padded_shard < vocab <= tp * padded_shard):
        raise ValueError('unsupported padded vocabulary partition')
    start = rank * padded_shard
    return start, min(start + padded_shard, vocab)


def target_capacities(config, min_shard):
    from lighthead.integration.public_runtime import tp2_capacities
    from lighthead.native.lt_backend.gate import geometry

    shapes = {}
    seeds = config['seed_count']
    for rows in config['batch_sizes']:
        if rows * seeds > min_shard:
            continue
        grid = geometry(min_shard, 1, seeds, rows, limit=4096, speculative=True)
        _, hint = tp2_capacities(rows, config, speculative=True)
        seed = next(cap for cap in grid if cap >= rows * seeds)
        final = next((cap for cap in grid if cap >= hint), grid[-1])
        shapes[rows] = (sorted({seed, final}), final)
    return shapes


def merge_winners(packet, vocab, padded_shard, tp):
    """Return global token IDs, or None to send all ranks to stock."""
    import torch

    if packet.ndim != 2 or packet.shape[1] != tp or packet.dtype != torch.int64:
        raise ValueError('invalid sharded winner packet')
    ids = packet >> 16
    values = (packet & 65535).to(torch.int16).view(torch.float16)
    starts = torch.arange(tp, device=packet.device) * padded_shard
    valid = (ids >= starts) & (ids < starts + padded_shard) & (ids < vocab)
    if not bool((valid & torch.isfinite(values)).all().item()):
        return None
    # argmax takes the first maximum. Shard ranges are ordered by original ID.
    return ids.gather(1, values.argmax(dim=1, keepdim=True)).squeeze(1)


class DistributedGreedyProjection(GreedyProjection):
    def __init__(self, paths, scratch, counts, gather, vocab, padded_shard, tp, speculator):
        super().__init__(paths, scratch, counts, 'target')
        self.gather = gather
        self.vocab = vocab
        self.padded_shard = padded_shard
        self.tp = tp
        self.speculator = speculator

    def project(self, hidden_states):
        import torch

        # The unsharded runner selects this scope using the replicated row count
        # and sampler state. Even a locally ineligible rank sends a packet.
        path = self.paths[hidden_states.shape[0]]
        if (getattr(self.speculator, 'draft_logits', None) is None
                and hidden_states.shape == path.x.shape and hidden_states.dtype == path.x.dtype
                and hidden_states.device == path.x.device
                and (self.scratch is None or self.scratch.admits(torch.cuda.current_stream(path.x.device)))):
            packet = path.run(hidden_states)
        else:
            packet = path.x.new_full((path.m, 1), -1, dtype=torch.int64)

        token = merge_winners(self.gather(packet, dim=-1), self.vocab, self.padded_shard, self.tp)
        if token is None:
            self.counts['spec_target_fallback'] += 1
            return None
        self.counts['spec_target_accelerated'] += 1
        if self.counts['spec_target_accelerated'] == 1 and path.rank == 0:
            print(f'[LightHead] TP{self.tp} speculative target accelerated M={path.m}', flush=True)
        # For this guarded path vLLM only observes argmax. It still handles the
        # draft comparison, first rejection, bonus token and prefill masking.
        logits = hidden_states.new_full((path.m, self.vocab), -torch.inf)
        return logits.scatter_(1, token[:, None], 0.0)
