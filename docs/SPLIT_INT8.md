# Experimental split INT8 refinement (TP1 FP16)

Default LightHead is unchanged. This opt-in Native head replaces the independent
INT5 plus three fitted sign planes with one uniform 8-bit code and two packed
digits. With high bits B=5 and low bits L=3, define F=2^L and O=F/2.
For each 128 consecutive channels, store a FP16 coarse scale S; the fine step
is S/F (exact power-of-two rescaling in FP32/FP64).

    c = clamp(round(w/(S/F)) + O, -128, 127)
    hi = c >> L
    lo = c & (F-1)
    w8 = hi*S + (lo-O)*(S/F)

This is an 8-bit code with a centered low digit (shifted zero point), not
independent fitting or a standard symmetric INT8 zero point. Centering avoids
a one-sided truncation bias in the coarse projection. The coarse Humming
projection stores only the signed high digit, while the low digit uses exactly
L bits per weight in a separate contiguous bitstream. Scales are duplicated
because Humming transforms its weight layout. No dense INT8 copy is retained.
The original FP16 head is always retained.

1. Run Humming Native INT-B full-vocabulary projection.
2. Select the 32 coarse top candidates (existing configurable seed count);
   perform the original qualified FP16 seed GEMM. Compute the cutoff from
   the kth seed **lower** bound, not from an approximate or unqualified logit.
3. Keep every non-seed with upper bound >= cutoff, including ties.
4. Decode only those survivors' low digits; use both outward-directed
   products and reductions to add the low correction. Intersect the old and
   new intervals and compact remaining candidates in one kernel launch.
5. Reuse the original candidate union, qualified native final FP16 GEMM,
   sampling certificate, conditional CUDA graph and fallback. Never truncate
   an overflowing list. Dynamic top-k > seed count uses the existing full
   initial lower-bound cutoff route.

Metadata covers both exact decoded high weights and their FP16-rounded
representations, at each stage, using the same outward norm helpers and
weighted Cauchy–Schwarz bounds as the progressive implementation. The
low residual is constructed from the actual packed digits and stored scale.
The original arithmetic and native qualification assumptions still apply;
this is not a new proof of unconditional FP16 or sampler bit equality.

## Screening/refinement launch modes

| Mode | Initial screening | Low digit refinement | Scheduling |
| --- | --- | --- | --- |
| progressive (default, no split options) | separate | 1-bit x3 in original fused residual kernel | original |
| split | separate | one low-digit kernel | initial survivor list |
| fused | fused in one kernel | same kernel | fixed vocabulary tiles |
| persistent | fused in one kernel | same kernel | CTA tickets per batch row |

Fused and persistent retain the existing final validation, union packing,
qualified native rescore, sampler, and fail-closed fallback. Each initial
vocabulary tile writes final bounds once; no intermediate candidate list or
intermediate bound reload is needed. The persistent ticket counter is reset
on every graph replay. A CTA never waits for another CTA: each ticket is
unique, and its work ends after the final vocabulary tile. All three split
strategies use the same quantized weight representation and error bounds.
Changing the tile may change the floating-point reduction tree; correctness
means retaining all true top-k ties, not necessarily identical conservative
candidate lists. Runtime top-k greater than the seed count runs the original
full-initial-lower-bound cutoff plus separate refinement in a flat conditional
graph node. This is slower but preserves the exact fallback contract.

To serve the fused path:

```bash
USE_LIGHTHEAD=1 LIGHTHEAD_SPLIT_INT8_HIGH_BITS=5 \
LIGHTHEAD_SPLIT_INT8_MODE=fused LIGHTHEAD_SPLIT_INT8_TILE=32 \
vllm serve JunHowie/Qwen3-8B-GPTQ-Int4 --dtype half --tensor-parallel-size 1 --max-num-seqs 16
```

Mode accepts `split` (default), `fused`, `persistent`; tile accepts
16, 32, 64, 128 for the last two modes. The checkpoint, bit split, mode
and tile enter the runtime variant/fingerprint. The auxiliary weights are
unchanged across modes for the same high bits.

## One-command comparison

```bash
CUDA_VISIBLE_DEVICES=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 \
python3 scripts/benchmark_refinement.py \
  --model JunHowie/Qwen3-8B-GPTQ-Int4 --assume-rn \
  --batch-sizes 1 2 4 8 16 32 64 \
  --high-bits 5 6 --modes split fused persistent --tiles 32 \
  --out runs/refinement_matrix
```

The default uses fixed output lengths to isolate exact decode M (use
`--staggered` for the dynamic M workload). Each arm saves its own native
reference and throughput runs. The controller pins the checkpoint once,
checks workload equality and token IDs across arms, and writes
`comparison.csv` (mean/median throughput, gain versus progressive, token
agreement, fast coverage, fallback rate, mean packed union) and
`matrix.json` (per-arm return codes; failed or mismatched arms are not hidden).
It exits nonzero if any arm fails or mismatches. Add `--audit` for a separate
same-state Head audit of every completed arm. For faster first tests use
`--batch-sizes 1 8 16 --high-bits 5 --speed-repeats 1 --waves 2`.
For the full sweep, use `--high-bits 3 4 5 6 7 --tiles 16 32 64 128`.
The full sweep can be expensive since each arm initializes independent engines.

## Candidate pipeline microbenchmark

```bash
CUDA_VISIBLE_DEVICES=0 python3 scripts/benchmark_refinement_head.py \
  --model JunHowie/Qwen3-8B-GPTQ-Int4 --assume-rn \
  --batch-sizes 1 2 4 8 16 --high-bits 5 6 --tiles 16 32 64 \
  --out runs/refinement_head.csv
```

This CUDA-event microbenchmark loads actual LM head weights and times a
captured candidate graph (Humming + seed FP16 GEMM + screening/refinement,
excluding final rescore/sampling). Same quantized payload is reused across
launch modes, and the same bank of input states is used across every arm.
Initial/final non-seed candidate counts, interval checks, list consistency,
and top-k containment are recorded outside the timed graph. Hidden states
are synthetic RMSNorm-scaled Gaussian by default; pass
`--hidden-states captured.pt` for a saved tensor [rows, hidden], with at
least samples*max(batch_sizes) rows. The seed GEMM uses F.linear here rather
than the serving-qualified Lt descriptors; do not treat the timings as full
production Head latency.

```bash
python -m pytest -q tests/test_split_variant.py tests/test_split_int8.py
```

CUDA tests cover all three launch modes, replay, zero-input ties,
pruned bounds, and mixed-size runtime K across replays (conditional graph
bindings required for the conditional capture test). No measured speedup or
universal exactness claim is made before real GPU tests.

## Run comparison (manual legacy split)

Choose 3, 4, 5, 6, or 7 high bits; total width stays 8. Unset
LIGHTHEAD_SPLIT_INT8_HIGH_BITS to use baseline. The additional backend is
limited to TP1 FP16. The existing CUDA graph and capacity machinery is reused.
A new variant/fingerprint gets separate qualification cache entries.

```bash
export CUDA_VISIBLE_DEVICES=0
export VLLM_ENABLE_V1_MULTIPROCESSING=0

python3 scripts/benchmark_speed.py \
  --model JunHowie/Qwen3-8B-GPTQ-Int4 --assume-rn --tp 1 \
  --batch-sizes 1 2 4 8 16 --max-model-len 1024 \
  --waves 4 --output-len 512 --stock-repeats 3 --speed-repeats 3 \
  --require-match --out runs/progressive

for B in 4 5 6; do
  python3 scripts/benchmark_speed.py \
    --model JunHowie/Qwen3-8B-GPTQ-Int4 --assume-rn --tp 1 \
    --batch-sizes 1 2 4 8 16 --max-model-len 1024 \
    --waves 4 --output-len 512 --stock-repeats 3 --speed-repeats 3 \
    --split-int8-high-bits "$B" --require-match --out "runs/split_${B}"
done

python3 scripts/verify_same_state.py --from-run runs/split_5 \
  --out runs/split_5_audit --assume-rn --audit-head
```

The benchmark worker explicitly propagates the CLI setting into its sanitized
environment; the saved workload settings preserve the variant for same-state
replay. Inspect summary.csv and startup.json for selected shapes, speed,
agreement, and fast-path coverage. A match obtained by all-stock fallback
is not evidence of acceleration. Compare absolute throughput against the
progressive arm, not just gains versus each stock run.

GPU smoke test: `python -m pytest -q tests/test_split_int8.py`.
It checks both candidate APIs, stages, ties in containment checks, and CUDA graph
replay on new inputs; synthetic tests do not qualify native descriptors.
The full same-state audit above is needed on realistic hidden states.

## Expected trade-off, not measurements

Fewer serial residual bounds and branches; greater low-bit traffic because
every initial survivor reads all L bits. The current three sign planes are
already fused into one kernel, so any speedup comes from less per-candidate
work and better final quantization, not eliminating three kernel launches.
Centered splitting replaces the old individually optimized base scales;
initial candidate counts and final capacity overflow may worsen. Compare
initial and final candidate counts, fallback rates, actual throughput and
additional memory across configurations. No performance or GPU correctness
claim is made before running these tests.
