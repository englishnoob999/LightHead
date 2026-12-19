# TP2 progressive INT5: query-rescore optimization experiments

The previous strict progressive and query-fallback experiments remain available.
The default serving behavior is unchanged. These modes are experimental,
non-speculative TP2 only, FP16 LM head, progressive INT5 (the transformer can
use GPTQ INT4).

| Matrix arm | Query mode | Union | Nonseed rescore |
|---|---|---|---|
| progressive | none | yes | qualified union GEMM; entire batch fallback |
| progressive_query_fallback | legacy | yes | previous scalar candidate rescue |
| progressive_query_hybrid_tiled | hybrid_tiled | yes | 4-candidate FP32-reduction tile on unresolved rows |
| progressive_query_direct_tiled | direct_tiled | **no** | same tile, all valid queries |
| progressive_query_direct_fused | direct_fused | **no** | fused short list, tiled for longer lists |

The optimized tile loads the hidden vector once per CTA and calculates only
nonseed candidates; the qualified FP16 seed scores already exist. The fused
short-list path also packs the local top-k within its CTA, without an
intermediate write. At D=4096 it handles up to 4 nonseed candidates; at D=2048
up to 8. The tile is bounded by 16K elements for ordinary hidden sizes.
The tiled packet kernel uses a small sort for lists fitting 64 slots, otherwise
sorts the entire list. The maximum rescue list still includes 512 candidates;
the original bucketed per-query dense path handles larger or invalid lists.

The optimized modes also combine sampler routing predicates, final local head
status/counters, and the one readback decision into fewer GPU launches.
No new autotune or capacity search is introduced. The existing Native startup
qualification still runs as before. All speed paths retain one compact NCCL
AllGather, no host sizing of rescue work, and the same packet width (seed_count).
Direct modes skip the vocabulary-wide **union** scan; the original screening,
refinements, validation and native seed GEMM remain unchanged.

## E2E matrix (repeat 1)

```bash
python scripts/benchmark_refinement.py \
  --model InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 \
  --tp 2 --tp2-query-optimize \
  --batch-sizes 1 2 4 8 16 32 64 \
  --max-model-len 1024 --input-len 128 --output-len 512 \
  --waves 2 --stock-repeats 1 --speed-repeats 1 \
  --assume-rn --out runs/qwen35_tp2_query_opt
```

To limit new arms: --tp2-query-modes hybrid_tiled direct_fused (progressive
is still included as baseline). The old --tp2-query-fallback-only flag still
runs exactly the old comparison.

For a single arm use scripts/benchmark_speed.py with --tp2-query-fallback
--tp2-query-mode direct_fused (or other mode). Serving opt-in:
LIGHTHEAD_TP2_QUERY_FALLBACK=1 LIGHTHEAD_TP2_QUERY_MODE=direct_fused.

The existing global route counters are unchanged: in a direct arm all
successful sparse rows count as sparse_rescue_rows, not primary_rows; that
is a chosen projection path, not a dense fallback. Additional counters are
rank-local (summed across rank and query) and sampled only during diagnostic
flushes: rank_local_fused_rows, rank_local_tiled_rows, rank_local_head_rows,
mean_terminal_nonseed (validated nonseed list length), rank_local_fused_pct.
They include local accepted work even if the other rank later bypasses.
mean_packed_union is blank for direct arms because it was not constructed.

Profile a separate single-arm run with --tp-profile. In rank diagnostics,
query_union_gpu is present for optimized modes, along with
query_primary_gpu, query_sparse_rescue_gpu, query_dense_fallback_gpu,
local_head_gpu, nccl_gpu, sampler_gpu, and decision_gpu. Profiled throughput
must not be compared to the ordinary E2E rates.

## Same-state diagnostic

After the E2E run, use an arm's directory (not the matrix directory):

```bash
python scripts/verify_tp2_query_shadow.py \
  --from-run runs/qwen35_tp2_query_opt/progressive_query_direct_fused \
  --batch-sizes 16 32 64 --waves 1 --output-len 128 \
  --assume-rn --out runs/qwen35_tp2_query_shadow
```

Optional --query-mode overrides the source arm's rescore mode. Both ranks
compute the stock reference on the *same live hidden rows* and use the same
seeded sampler context. This diagnostic has no timing and excludes existing
whole-Stock bypass/fallback rows from the checked count. shadow_accuracy.csv
reports checked/mismatched rows, native token absent from compact packet,
and reference/actual rank disagreement. Match is not guaranteed: FP16
rounding and cutoff ties are intentionally relaxed for these TP2 query paths.
Exit 2 means mismatch observed; the complete report remains available.

GPU smoke: pytest -q tests/test_tp2_query_fallback.py
CPU report regression: pytest -q tests/test_tp2_query_opt_report.py
