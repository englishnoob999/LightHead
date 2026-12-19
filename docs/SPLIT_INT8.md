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

## Run comparison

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
