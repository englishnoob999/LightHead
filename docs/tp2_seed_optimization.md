# TP2 row-local seed projection experiment

The TP2 optimized query path still uses a gathered FP16 seed GEMM: with M
queries and S seeds each, its output contains M × (M × S) logits (possibly
more due to the qualified descriptor padding). Only M × S entries are used
for the seed bounds. This experiment changes only that projection, not the
INT5 screening, three residual refinements, final rescore or sampler.

| Mode | Projection | Output |
| --- | --- | --- |
| native (default) | Existing gather + native GEMM | Padded full GEMM |
| rowwise | One FP32 reduction per query/seed using the original FP16 weights | M × S FP16 |
| rowwise_splitk | Fixed 1024-element hidden-dimension chunks; FP32 partials reduced in the existing seed interval kernel | M × S × P FP32 |

The new modes avoid the temporary gathered seed weight matrix and unnecessary
cross-query products. Split-K increases CTA parallelism at low concurrency,
without an independent inter-split reduction launch. Both apply exactly one
FP16 RN-even rounding to the reduced score. The existing outward seed interval
continues to account for both projection and stock FP32 accumulation errors.
That error model does not imply bitwise FP16 score identity. Different seed
rounding may change interval widths and the candidate counts; test same-state
quality with stock. Lower arithmetic work is not itself a speedup guarantee:
the native GEMM uses Tensor Cores while these experimental kernels use
FP32 reductions.

Only opt-in TP2, non-speculative FP16 progressive query fallback, with
hybrid_tiled, direct_tiled, or direct_fused final rescore, is supported. TP1
and the legacy implementation remain unchanged. The existing qualification
and seed geometry checks still apply; no new autotune is introduced.

## E2E comparison

```bash
python scripts/benchmark_refinement.py \
  --model InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 \
  --tp 2 --tp2-seed-optimize --assume-rn \
  --batch-sizes 1 2 4 8 16 32 64 --waves 2 \
  --stock-repeats 1 --speed-repeats 1 \
  --out runs/qwen35_tp2_seed_opt
```

Arms: progressive, progressive_query_direct_fused (native seed),
progressive_query_direct_fused_seed_rowwise, and
progressive_query_direct_fused_seed_rowwise_splitk.
Use `--tp2-seed-query-mode direct_tiled` (or hybrid_tiled) to hold a different
final rescore fixed. The CSV includes `tp2_seed_mode`,
`gain_vs_native_seed_pct` for like-for-like query modes, the existing
candidate/coverage diagnostics, and stock/token-match status. Mismatches
remain visible even when the comparison exits nonzero.

For a single arm use benchmark_speed.py with
`--tp2-query-fallback --tp2-query-mode direct_fused --tp2-seed-mode rowwise_splitk`.
For separate timing, add `--tp-profile` (instrumented measurements);
the per-shape profile reports seed_projection_gpu, seed_interval_gpu, and
seed_total_gpu. Do not mix instrumented and non-instrumented E2E throughput.

## Same-state shadow and GPU checks

```bash
python scripts/verify_tp2_query_shadow.py \
  --from-run runs/qwen35_tp2_seed_opt/progressive_query_direct_fused_seed_rowwise_splitk \
  --out runs/qwen35_tp2_seed_splitk_shadow --assume-rn

python -m pytest -q tests/test_tp2_seed_rescore.py tests/test_tp2_query_opt_report.py
```

The shadow tool also accepts `--seed-mode native|rowwise|rowwise_splitk` on
a compatible earlier run manifest. GPU checks exercise seed bounds, invalid
IDs, runtime cutoff, and graph replay; the E2E and shadow measurements are
still required to qualify the experimental path.
