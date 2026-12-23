"""Merge certified vocabulary-shard winners for compact greedy verification."""
from lighthead.integration.shape_policy import MAX_SPEC_M, MAX_SPEC_SEED_UNION


def target_supported(runner, spec, rejection_sampler_type):
    from lighthead.integration.vllm.speculative import target_configuration_issue
    return target_configuration_issue(runner,spec,rejection_sampler_type) is None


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
        if uses_split_seeds(config, rows):
            if min_shard >= MAX_SPEC_SEED_UNION:
                shapes[rows] = ([MAX_SPEC_SEED_UNION], MAX_SPEC_SEED_UNION)
            continue
        if rows * seeds > min_shard:
            continue
        grid = geometry(min_shard, 1, seeds, rows, limit=4096, speculative=True)
        _, hint = tp2_capacities(rows, config, speculative=True)
        seed = next(cap for cap in grid if cap >= rows * seeds)
        final = next((cap for cap in grid if cap >= hint), grid[-1])
        shapes[rows] = (sorted({seed, final}), final)
    return shapes


def uses_split_seeds(config, rows):
    return config.get('split_speculative_seeds', False) and (
        rows > MAX_SPEC_M or rows * config['seed_count'] > MAX_SPEC_SEED_UNION
    )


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


class DistributedGreedyProjection:
    def __init__(self, paths, scratch, counts, gather, vocab, padded_shard, tp, speculator):
        self.paths = paths
        self.scratch = scratch
        self.counts = counts
        self.gather = gather
        self.vocab = vocab
        self.padded_shard = padded_shard
        self.tp = tp
        self.speculator = speculator

    def project(self, hidden_states):
        import torch

        # The runner uses replicated batch metadata to enter the same collective
        # on each rank. A locally ineligible rank still sends a sentinel packet.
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
            if self.counts['spec_target_fallback']==1 and path.rank==0:
                print(f'[LightHead] TP{self.tp} speculative target collective fallback M={path.m}',flush=True)
            return None
        self.counts['spec_target_accelerated'] += 1
        if self.counts['spec_target_accelerated'] == 1 and path.rank == 0:
            print(f'[LightHead] TP{self.tp} speculative target accelerated M={path.m}', flush=True)
        # The three greedy consumers share the same finite certified winner.
        return token[:, None].expand(-1, 3)
