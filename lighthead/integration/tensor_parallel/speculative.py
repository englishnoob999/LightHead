"""Merge certified vocabulary-shard winners for compact greedy verification."""
from lighthead.integration.shape_policy import MAX_SPEC_M, MAX_SPEC_SEED_UNION, dispatch_shapes
from lighthead.integration.vllm.speculative import qualify_speculative_dispatch, stage_speculative_input, padded_projection_matches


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


def target_capacities(config, min_shard, sampling_k=None):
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
        grid = geometry(min_shard, sampling_k or 1, seeds, rows, limit=4096, speculative=True)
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


def qualify_distributed_padding(paths, stock, full_projection, gather, agree,
                                vocab, padded_shard, tp, *, padding=False):
    """Every rank must accept the actual-M mapping before dispatching it."""
    import torch
    def probe(rows, path):
        dev = path.x.device
        gen = torch.Generator(device=dev).manual_seed(27139 + rows)
        for scale in (.125, 1.0):
            real = torch.randn((rows,path.d), device=dev, dtype=path.x.dtype, generator=gen) * scale
            stage_speculative_input(path.x, real)
            local_ok = padded_projection_matches(stock, real, path.x)
            # Do not short circuit a collective because a local rank failed.
            full_ok = padded_projection_matches(full_projection, real, path.x)
            if agree(local_ok and full_ok, dev) != tp:
                return False
            reference = full_projection(real).argmax(dim=1)
            path.graph.replay()
            token = merge_winners(gather(path.y[:rows], dim=-1), vocab, padded_shard, tp)
            # All ranks use the real-M original stock projection on sentinel.
            if agree(token is None or torch.equal(token, reference), dev) != tp:
                return False
        return True
    plan = qualify_speculative_dispatch(paths, padding=padding, probe=probe)
    if padding:
        for path in paths.values():
            path.stats.zero_()
    return plan


class DistributedGreedyProjection:
    def __init__(self, paths, scratch, counts, gather, vocab, padded_shard, tp, speculator, *, dispatch=None):
        self.paths = paths
        self.dispatch = dispatch_shapes(paths) if dispatch is None else dispatch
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
        rows = hidden_states.shape[0]
        path = self.paths[self.dispatch[rows]]
        if (getattr(self.speculator, 'draft_logits', None) is None
                and hidden_states.shape[1:] == path.x.shape[1:] and 0 < rows <= path.m
                and hidden_states.dtype == path.x.dtype
                and hidden_states.device == path.x.device
                and (self.scratch is None or self.scratch.admits(torch.cuda.current_stream(path.x.device)))):
            if rows == path.m:
                packet = path.run(hidden_states)
            else:
                stage_speculative_input(path.x, hidden_states)
                path.graph.replay()
                packet = path.y[:rows]
        else:
            packet = path.x.new_full((rows, 1), -1, dtype=torch.int64)

        token = merge_winners(self.gather(packet, dim=-1), self.vocab, self.padded_shard, self.tp)
        if token is None:
            self.counts['spec_target_fallback'] += 1
            if self.counts['spec_target_fallback']==1 and path.rank==0:
                print(f'[LightHead] TP{self.tp} speculative target collective fallback M={path.m}',flush=True)
            return None
        self.counts['spec_target_accelerated'] += 1
        if rows != path.m:
            k=f'spec_target_padded_m{rows}_q{path.m}'
            self.counts[k]=self.counts.get(k,0)+1
            if self.counts[k]==1 and path.rank==0:
                print(f'[LightHead] TP{self.tp} speculative target padded M={rows} Q={path.m}',flush=True)
        if self.counts['spec_target_accelerated'] == 1 and path.rank == 0:
            print(f'[LightHead] TP{self.tp} speculative target accelerated M={path.m}', flush=True)
        # The three greedy consumers share the same finite certified winner.
        return token[:, None].expand(-1, 3)

def record_bf16_mtp_route(counts,rows,device,rank):
    """Host-only accounting of all verification steps, including Stock bypass."""
    route='device' if device else 'stock'
    for kind,value in (('steps',1),('rows',rows)):
        for name in (f'bf16_mtp_{kind}',f'bf16_mtp_{route}_{kind}'):
            counts[name]=counts.get(name,0)+value
    key=f'bf16_mtp_{route}_m{rows}_steps'
    counts[key]=counts.get(key,0)+1
    if rank==0 and (counts[key]==1 or counts['bf16_mtp_steps']%128==0):
        print(f'[LightHead] TP2 BF16 MTP coverage M={rows} route={route} '
              f'device_steps={counts.get("bf16_mtp_device_steps",0)}/{counts["bf16_mtp_steps"]} '
              f'device_rows={counts.get("bf16_mtp_device_rows",0)}/{counts["bf16_mtp_rows"]}',flush=True)

def record_spec_device_route(counts,rows,device,rank):
    # Replicated host scheduling geometry, no device readback. A non-device
    # step may use an accelerated host route, so do not label it Stock.
    if rank!=0:return
    for name,value in (('spec_all_steps',1),('spec_all_rows',rows),
                       ('spec_all_device_steps',int(device)),('spec_all_device_rows',rows if device else 0)):
        counts[name]=counts.get(name,0)+value
    step=counts['spec_all_steps']
    if step==1 or step%128==0:
        print(f'[LightHead] TP2 spec all coverage device_steps={counts["spec_all_device_steps"]}/{step} '
              f'device_rows={counts["spec_all_device_rows"]}/{counts["spec_all_rows"]}',flush=True)
