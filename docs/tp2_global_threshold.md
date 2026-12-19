# TP2 global cutoff and imbalance experiment

The previous TP2 profile had local Head times of ~1.39 and ~3.71 ms on
ranks 0 and 1 (C=64). Rank 0 spent ~2.34 ms in the final AllGather
while rank 1 spent ~16 us. This suggests an arrival imbalance, not a
2.34 ms intrinsic NCCL transfer.

The new fixed-request opt-in mode `direct_fused_global` adds a vector
FP32 MAX AllReduce on the existing dedicated graph communicator after
the native seed projection and seed interval, before initial screening.
All ranks participate unconditionally during warmup, capture, replay,
force and bypass. Invalid/nonfinite seed bounds and forced ranks do not
contribute. No additional host predicate is introduced.

For query k, each valid local kth lower bound is also a lower bound
on the global kth logit. The maximum is therefore safe for pruning
nonseed candidates with upper endpoint strictly below that threshold.
All S seed candidates remain in the mask; S>=k, so each rank can still
send the same fixed-width packet with at least k valid entries. A
pruned local top-k entry cannot belong to the global top-k under the
same bound model. The relaxed FP16/tie and sampler limitations of the
existing direct_fused path remain. This is not a claim of bitwise identity.

Only fixed TP2 progressive INT5 diagnostic/benchmark requests with native
seed projection are enabled. All other modes and defaults remain unchanged.

## Rank-wise diagnostic profiles

Run the same command twice with `--tp2-query-mode direct_fused` and
`--tp2-query-mode direct_fused_global`, changing the output path.

```bash
python scripts/benchmark_speed.py \
  --model InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 \
  --tp 2 --tp2-query-fallback --tp2-query-mode direct_fused \
  --tp-profile --batch-sizes 1 16 32 64 --head-shapes 1 16 32 64 \
  --max-m 64 --fixed-m --waves 1 --output-len 128 \
  --max-model-len 1024 --assume-rn --out runs/tp2_local_profile
python scripts/summarize_tp2_profile.py runs/tp2_local_profile
```

New stages: coarse (permutation + INT5 projection), seed preparation
(norms + top-k), threshold exchange, initial screen, refinement, validation.
Candidate counts exclude the always-retained seeds and include all
attempted rows. The profiler records per-step mean and maximum per rank
for initial and each refinement stage; fused counters use per-CTA
accumulation, not full interval snapshots. Profile instrumentation adds
work inside refinement and after the graph timing span; do not use it to
claim uninstrumented E2E speed.

## Non-instrumented E2E

```bash
python scripts/benchmark_refinement.py \
  --model InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 \
  --tp 2 --tp2-query-optimize \
  --tp2-query-modes direct_fused direct_fused_global \
  --batch-sizes 1 2 4 8 16 32 64 --waves 2 \
  --stock-repeats 1 --speed-repeats 1 --assume-rn \
  --out runs/tp2_global_matrix
```

Includes progressive control, local direct_fused, and global direct_fused.
The CSV adds gain_vs_direct_fused_pct. Run the same-hidden-state shadow
test separately:

```bash
python scripts/verify_tp2_query_shadow.py \
  --from-run runs/tp2_global_matrix/progressive_query_direct_fused_global \
  --batch-sizes 16 32 64 --output-len 128 --waves 1 --assume-rn \
  --out runs/tp2_global_shadow
```

Measure both speed and actual sampled-token agreement before adopting.
The extra collective can outweigh any saved refinement work, especially
at low concurrency. Do not assume the rank imbalance is caused by
candidate counts until comparing the new counters.
