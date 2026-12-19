# TP2 same-state global threshold audit

This extends the existing untimed query shadow; no changes to the
production head graph, its inputs, communication, sampler or memory.
The model follows LightHead's trajectory and the original vLLM head and
sampler use those identical selected hidden rows with identical request
seed/position. Every non-full-stock attempted row is checked.

```bash
python scripts/verify_tp2_query_shadow.py \
  --from-run runs/tp2_global_matrix/progressive_query_direct_fused_global \
  --batch-sizes 1 2 4 8 16 32 64 --output-len 512 --waves 2 --assume-rn \
  --out runs/tp2_global_full_shadow
```

The shorter 128-token, one-wave audit is also supported. The source arm's
mode is reused by default; --query-mode can override it. The output
shadow_accuracy.csv records:

- mismatched_rows, token_match_pct, native_not_in_packet, rank disagreement:
  existing actual sampled token comparison.
- topk_id_missing: exact IDs returned by torch.topk missing from the compact
  packet. Ties may select different IDs; this alone is not a failing result.
- topk_strict_missing: missing tokens strictly above the native global kth
  value; topk_tie_shortfall: too few packet entries at that cutoff to fill K.
  topk_cutoff_ties_missing also counts all omitted cutoff ties, including
  beyond K (diagnostic, not an automatic failure in relaxed mode).
- packet_topk_wrong_rows: re-rank the raw compact FP16 scores and compare
  selected native score values with the native top-k value multiset
  (tie IDs are allowed; an alternate strictly lower value is not).
- mask_missing: native global cutoff-or-higher entries dropped by the
  rank-local screening mask on a valid sparse route. Unlike packet top-k,
  the screening mask is expected to retain every cutoff tie. Dense rescue
  rows are excluded from mask validation; mask_checked_rank_rows reports
  the number of rank×query checks.
- threshold_violation_rows: a used rank cutoff exceeds the actual
  native global kth value, or is nonfinite.
- retained_logits, retained_logit_bit_mismatch,
  retained_logit_value_mismatch, logit_max_abs_error: comparison of raw
  packet FP16 values with native FP16 logits (before temperature).
  Signed-zero bit mismatches count only in the bit metric.
- packet_invalid_rows, reference_invalid_rows: malformed packet, duplicate
  IDs, insufficient rank packet count, decoder mismatch or invalid native
  reference.

Counts of missing rank-local mask IDs are summed over disjoint shards;
global row failures are ORed across ranks. Max absolute error is a maximum
over all retained entries and both native observers, not a sum of errors.
Raw FP16 logit differences and exact cutoff-tie ID differences are
reported, not treated as unconditional failures in this relaxed method.

Exit status 2 signals actual sampled-token disagreement or a failing
global top-k/mask/threshold/packet audit. Coverage is checked explicitly;
full-stock rows and unsupported/prefill rows are not called verified.
This is empirical evidence on observed hidden states, not a proof of
bitwise FP16 identity or every possible sampling configuration.

The audit is intentionally slower and uses temporary diagnostic buffers;
it must not be mixed with speed or VRAM benchmarking.
