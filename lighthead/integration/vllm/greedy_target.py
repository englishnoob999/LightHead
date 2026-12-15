"""Token-only sampling for the vLLM 0.34 standard greedy target.

Winner columns are draft verification, bonus draw, and ordinary sampling.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _local_maximum(Logits, Values, Indices, Done, VOCAB: tl.constexpr,
                   BLOCKS: tl.constexpr, BLOCK: tl.constexpr, FP64: tl.constexpr,
                   ROW_MASK: tl.constexpr):
    row = tl.program_id(0)
    if ROW_MASK:
        if tl.load(Done + row):
            return
    block = tl.program_id(1)
    token = block * BLOCK + tl.arange(0, BLOCK)
    logits = tl.load(Logits + row * VOCAB + token, token < VOCAB, -float("inf"))
    logits = logits.to(tl.float64) if FP64 else logits.to(tl.float32)
    value, index = tl.max(logits, axis=0, return_indices=True)
    tl.store(Values + row * BLOCKS + block, value)
    tl.store(Indices + row * BLOCKS + block, block * BLOCK + index)


@triton.jit
def _combine_maxima(Values, Indices, Tokens, Done, BLOCKS: tl.constexpr,
                    BLOCK: tl.constexpr, VERIFICATION: tl.constexpr, ROW_MASK: tl.constexpr):
    row = tl.program_id(0)
    if ROW_MASK:
        if tl.load(Done + row):
            return
    block = tl.arange(0, BLOCK)
    values = tl.load(Values + row * BLOCKS + block, block < BLOCKS, -float("inf"))
    nans = values != values
    best = tl.argmax(tl.where(nans, -float("inf"), values), axis=0)
    token = tl.load(Indices + row * BLOCKS + best)
    if VERIFICATION:
        tl.store(Tokens + row * 3, token)
    else:
        tl.store(Tokens + row * 3 + 1, token)
        first_nan = tl.min(tl.where(nans, block, BLOCK), axis=0)
        ordinary = tl.load(Indices + row * BLOCKS + tl.where(first_nan < BLOCK, first_nan, best))
        tl.store(Tokens + row * 3 + 2, ordinary)


def stock_target_tokens(logits, out, use_fp64, done=None):
    # Match vLLM's reductions for verification, the bonus draw, and ordinary
    # sampling. The two block widths and the NaN handling matter on fallback.
    rows, vocab = logits.shape
    for block_size, verification in ((8192, True), (1024, False)):
        blocks = triton.cdiv(vocab, block_size)
        fp64 = use_fp64 and not verification
        values = torch.empty((rows, blocks), device=logits.device,
                             dtype=torch.float64 if fp64 else torch.float32)
        indices = torch.empty((rows, blocks), device=logits.device, dtype=torch.int32)
        _local_maximum[(rows, blocks)](
            logits, values, indices, done, vocab, blocks, block_size, fp64,
            done is not None, num_warps=4,
        )
        _combine_maxima[(rows,)](
            values, indices, out, done, blocks, triton.next_power_of_2(blocks),
            verification, done is not None, num_warps=1,
        )


@triton.jit
def _verify_greedy(Tokens, Draft, Offsets, Sampled, Counts,
                   WIDTH: tl.constexpr, BLOCK: tl.constexpr,
                   TOKEN_ROW_STRIDE: tl.constexpr = 3, TOKEN_COL_STRIDE: tl.constexpr = 1):
    req = tl.program_id(0)
    start = tl.load(Offsets + req)
    end = tl.load(Offsets + req + 1)
    lane = tl.arange(0, BLOCK)
    row = start + lane
    valid = row < end
    is_draft = row + 1 < end
    target = tl.load(Tokens + row * TOKEN_ROW_STRIDE, is_draft, -1)
    draft = tl.load(Draft + row + 1, is_draft, -1)
    rejected = is_draft & ((draft < 0) | (target != draft))
    first_rejected = tl.min(tl.where(rejected, lane, WIDTH), axis=0)
    count = tl.minimum(end - start, first_rejected + 1)
    bonus = tl.load(Tokens + row * TOKEN_ROW_STRIDE + TOKEN_COL_STRIDE, valid & ~is_draft, -1)
    result = tl.where(lane < count, tl.where(is_draft, target, bonus), -1)
    tl.store(Sampled + req * WIDTH + lane, result, lane < WIDTH)
    tl.store(Counts + req, count)


def sample_target(tokens, batch, sampler, num_speculative_steps):
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    prefill_len = sampler.req_states.prefill_len.gpu
    if batch.num_draft_tokens:
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled

        draft, _ = gather_draft_sampled(
            batch.input_ids, batch.positions, batch.logits_indices,
            batch.expanded_idx_mapping, batch.expanded_local_pos, prefill_len,
        )
        width = num_speculative_steps + 1
        sampled = tokens.new_empty((batch.num_reqs, width))
        counts = torch.empty_like(batch.seq_lens[:batch.num_reqs])
        _verify_greedy[(batch.num_reqs,)](
            tokens, draft, batch.cu_num_logits, sampled, counts,
            width, triton.next_power_of_2(width), *tokens.stride(), num_warps=1,
        )
    else:
        sampled = tokens[:, 2:3].clone(memory_format=torch.contiguous_format)
        counts = batch.seq_lens.new_ones(batch.num_reqs)
    num_sampled, num_rejected = get_num_sampled_and_rejected(
        counts, batch.seq_lens, batch.cu_num_logits, batch.idx_mapping, prefill_len,
    )
    return SamplerOutput(
        sampled_token_ids=sampled, logprobs_tensors=None, num_nans=None,
        num_sampled=num_sampled, num_rejected=num_rejected, sampling_mask_tensors=None,
    )
