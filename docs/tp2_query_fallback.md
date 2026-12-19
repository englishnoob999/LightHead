# TP2 query-local fallback (experimental)

This opt-in route is for the existing FP16 LM head with progressive INT5
screening (non-speculative, TP=2). The transformer may use GPTQ INT4.
TP1 and the original TP2 route remain unchanged by default.

## Algorithm

1. Run the existing seed and residual screening with per-query bad flags.
2. Compact the union of valid rows. If it fits the existing qualified native
   capacity, gather and rescore the union with the existing FP16 Native GEMM.
3. For unresolved queries with at most 512 total candidates (including seeds),
   reuse the complete validated terminal list and FP16 seed scores. Rescore
   all nonseed candidates with indexed FP16 weights, FP32 reduction and FP16
   rounding. No pre-rescore candidate truncation.
4. Pack remaining unresolved local queries into the smallest fixed bucket
   (1, 2, 4, ... M); project the packed hidden rows against the full local shard.
   Extract local top-k before communication. Padding is necessary for CUDA Graph;
   no CPU sizing/readback or communication occurs inside conditional nodes.
5. Each rank sends at most seed_count scores/IDs per query, with status 1
   (union), 2 (sparse rescue), or 3 (dense rescue). The graph has one fixed
   compact NCCL AllGather. The worst status across the ranks is the query route.
6. On an inconclusive top-p certificate, filter the compact candidates and
   use the existing global-ID Gumbel helper. A malformed packet or unsupported
   request retains the original full Stock bypass/fallback.

The route intentionally relaxes bitwise FP16 equality (indexed/bucketed
projection can round differently) and cutoff-tie retention; top-k is selected
only after candidate rescoring. It is not the strict LightHead proof mode.
Metadata/eligibility issues can still cause batch fallback. Dynamic serving
requests with effective K > seed_count use Stock. TP>2 and speculative
verification are not part of this experiment.

## E2E comparison

Use the same model, CUDA devices, seeds, fixed lengths, and concurrency as
the previous comparison. Example:

```bash
python scripts/benchmark_refinement.py \
  --model InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 \
  --tp 2 --tp2-query-fallback-only \
  --batch-sizes 1 2 4 8 16 32 64 \
  --max-model-len 1024 --input-len 128 --output-len 512 \
  --waves 2 --stock-repeats 1 --speed-repeats 1 \
  --assume-rn --out runs/qwen35_tp2_query_fallback
```

The two arms are progressive and progressive_query_fallback. For ordinary
serving, enable LIGHTHEAD_TP2_QUERY_FALLBACK=1. In a single E2E benchmark,
use --tp2-query-fallback with scripts/benchmark_speed.py.

comparison.csv reports primary_rows, sparse_rescue_rows, dense_fallback_rows,
full_stock_rows and compact_sampler_rescue_rows. Each row is one sampled
query, **not** one decode step. Primary + sparse rescue are compact_fast_tokens;
dense + full_stock are the attempted tokens not using a sparse head. Sampler
rescue is an independent count and can overlap those routes. Status is
global across ranks; dense on either rank is counted once. Stock bypasses
outside eligibility are excluded from attempted tokens. On the old route,
all rows in a step inherit that step's status.

The existing token-match comparison is maintained; a mismatch is reported
rather than ignored. The matrix can exit 2 on mismatch while still writing
comparison.csv. A separate diagnostic run with benchmark_speed.py
--tp-profile (with/without --tp2-query-fallback) records GPU phase latencies
in rank diagnostics. Look at local_head_gpu, nccl_gpu, sampler_gpu,
query_primary_gpu, query_sparse_rescue_gpu, query_dense_fallback_gpu and
baseline fallback_gpu. Do not compare normal throughput with profiled throughput.

GPU tests: pytest -q tests/test_tp2_query_fallback.py
