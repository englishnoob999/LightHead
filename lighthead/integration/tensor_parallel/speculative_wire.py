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
