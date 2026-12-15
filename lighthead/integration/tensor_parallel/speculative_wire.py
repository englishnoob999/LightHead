"""One certified FP16 winner per verification row and vocabulary shard."""
import torch
import triton as tr
import triton.language as tl


@tr.jit
def _pack_winners(Keys, Values, Good, Packet, N:tl.constexpr,
                  CAP:tl.constexpr, VOCAB_START:tl.constexpr, BLOCK:tl.constexpr):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    active = (columns < CAP) & tl.load(Good)
    key = tl.load(Keys + row * CAP + columns, active, N)
    value = tl.load(Values + row * CAP + columns, active, -float('inf'))
    valid = (key >= 0) & (key < N) & (tl.abs(value) < float('inf'))
    padding = (key == N) & (value == -float('inf'))
    bad = tl.sum((active & ~(valid | padding)).to(tl.int32), 0) != 0
    best = tl.max(tl.where(valid, value, -float('inf')), 0)
    # Slot order varies with candidate packing. Resolve ties by vocabulary ID.
    token = tl.min(tl.where(valid & (value == best), key, N), 0)
    bits = best.to(tl.float16, fp_downcast_rounding='rtne').to(tl.int16, bitcast=True)
    word = ((token.to(tl.int64) + VOCAB_START) << 16) | (bits.to(tl.int64) & 65535)
    tl.store(Packet + row, tl.where((token < N) & ~bad, word, -1))


def encode_winners(keys, values, good, shard_vocab, vocab_start):
    rows, capacity = keys.shape
    packet = torch.empty((rows, 1), device=keys.device, dtype=torch.int64)
    _pack_winners[(rows,)](keys, values, good, packet, shard_vocab,
                          capacity, vocab_start, tr.next_power_of_2(capacity), num_warps=4)
    return packet


@tr.jit
def _union_winners(Ids, Count, Values, Mask, Bad, Packet, N: tl.constexpr,
                   CAP: tl.constexpr, START: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    count = tl.load(Count)
    if (count > 0) & (count <= CAP) & (tl.load(Bad) == 0):
        col = tl.arange(0, BLOCK)
        active = (col < CAP) & (col < count)
        token = tl.load(Ids + col, active, N)
        valid = active & (token >= 0) & (token < N)
        keep = valid & tl.load(Mask + row * N + token, valid, False)
        score = tl.load(Values + row * CAP + col, keep, -float("inf")).to(tl.float32)
        finite = tl.abs(score) < float("inf")
        failed = (active & ~valid) | (keep & ~finite)
        best = tl.max(tl.where(keep & finite, score, -float("inf")), axis=0)
        winner = tl.min(tl.where(keep & finite & (score == best), token, N), axis=0)
        if (winner < N) & (tl.sum(failed.to(tl.int32), axis=0) == 0):
            bits = best.to(tl.float16, fp_downcast_rounding="rtne").to(tl.int16, bitcast=True)
            tl.store(Packet + row, ((winner.to(tl.int64) + START) << 16) | (bits.to(tl.int64) & 65535))
        else:
            tl.atomic_or(Bad, 1, sem="relaxed")


def encode_union_winners(ids, count, values, mask, bad, packet, vocab_start):
    rows, cap = values.shape
    _union_winners[(rows,)](
        ids, count, values, mask, bad, packet, mask.shape[1], cap, vocab_start,
        tr.next_power_of_2(cap), num_warps=4,
    )
