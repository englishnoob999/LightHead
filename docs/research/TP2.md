# TP2 research and diagnostics

Use the [plugin guide](../PLUGIN.md) for serving and
[development](../DEVELOPMENT.md) for the current benchmark.
This page records TP2 communication, threshold, query-rescore and seed
projection experiments. The [TP numerical contract](../../lighthead/integration/tensor_parallel/PROOF.md)
explains the conditional correctness assumptions of the communication paths.

## Current defaults

Ordinary non-speculative TP2 progressive performance serving enables
query-local fallback by default. The live query mode is `direct_fused`;
the fixed-request benchmark/diagnostic default is `direct_fused_global`
with native seed projection. Both paths require compatible native heads,
two ranks and qualified arithmetic. FP16 and experimental BF16 are
supported on the ordinary progressive route.

| Setting | Runtime default | Benchmark option |
|---|---|---|
| `LIGHTHEAD_TP2_QUERY_FALLBACK` | Automatic | `--no-tp2-query-fallback` selects original batch fallback |
| `LIGHTHEAD_TP2_QUERY_MODE` | `direct_fused` live | `--tp2-query-mode MODE` |
| `LIGHTHEAD_TP2_SEED_MODE` | `native` | `--tp2-seed-mode MODE` |
| `LIGHTHEAD_TP2_CAPACITY_POLICY` | `reference` | `--tp2-capacity-policy reference` or `adaptive` |
| `LIGHTHEAD_TP2_CAPACITY` | 0 (automatic) | `--tp2-capacity N` |

The historical boolean-only flag `--tp2-query-fallback` (or
`LIGHTHEAD_TP2_QUERY_FALLBACK=1` without an explicit mode) selects
`legacy`. Omit both flags for the optimized defaults.

The automatic reference capacity is 256 for a one-request engine and
1024 for larger engines; the alternative adaptive policy uses 256/512/1024.
Qualification still decides actual availability, and ordinary TP2 capacity
is limited to 2048. TP2 defaults to private scratch.

Strict ordinary TP2 uses stock vLLM. The query-local route allows differences in native
16-bit rounding and cutoff ties; the compact packet is qualified for
value-top-k and actual sampling agreement needs same-state testing.

## Query-local rescore

The legacy query route runs progressive seed and residual screening with
per-query validity flags, compacts the union of valid rows, and uses the
qualified native union GEMM when capacity permits. It then independently
rescues unresolved queries with at most 512 total candidates using indexed
16-bit weights, FP32 reduction and native output rounding.

Queries still unresolved are packed into fixed buckets (1, 2, 4, …, M),
projected against the full local vocabulary shard, and reduced to local
top-k. Each rank sends a fixed-width compact packet of at most seed_count
scores and IDs per query through one NCCL AllGather. Global query status is
the worst route across both ranks. No host sizing or collective occurs inside
conditional nodes. Unsupported or malformed requests fall back to stock.
For dynamic requests, effective K above seed_count uses stock.

| Matrix arm | Query mode | Union | Nonseed rescore |
|---|---|---|---|
| progressive | none | yes | qualified union GEMM; entire batch fallback |
| progressive_query_fallback | legacy | yes | previous scalar candidate rescue |
| progressive_query_hybrid_tiled | hybrid_tiled | yes | 4-candidate FP32-reduction tile on unresolved rows |
| progressive_query_direct_tiled | direct_tiled | **no** | same tile, all valid queries |
| progressive_query_direct_fused | direct_fused | **no** | fused short list, tiled for longer lists |
| progressive_query_direct_fused_global | direct_fused_global | **no** | fused/tiled rescore with global seed cutoff |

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

The `direct_fused_global` mode builds on `direct_fused` and adds the
[global cutoff](#global-cutoff) exchange below.

### Compare query modes

```bash
python scripts/benchmark_refinement.py \
  --model InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 \
  --tp 2 --tp2-query-optimize \
  --tp2-query-modes legacy hybrid_tiled direct_tiled direct_fused direct_fused_global \
  --batch-sizes 1 2 4 8 16 32 64 --max-model-len 1024 \
  --input-len 128 --output-len 512 --waves 2 \
  --stock-repeats 1 --speed-repeats 1 --assume-rn \
  --out runs/qwen35_tp2_query_opt
```

The original progressive control is included. Use
`--tp2-query-fallback-only` for two-arm progressive versus legacy query
comparison. For a single arm with `benchmark_speed.py`, specify
`--tp2-query-fallback --tp2-query-mode MODE`.

### Interpret query counters

comparison.csv reports primary_rows, sparse_rescue_rows, dense_fallback_rows,
full_stock_rows and compact_sampler_rescue_rows. Each row is one sampled
query, **not** one decode step. Primary + sparse rescue are compact_fast_tokens;
dense + full_stock are the attempted tokens not using a sparse head. Sampler
rescue is an independent count and can overlap those routes. Status is
global across ranks; dense on either rank is counted once. Stock bypasses
outside eligibility are excluded from attempted tokens. On the old route,
all rows in a step inherit that step's status.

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

Rank-local counters describe local work, not independent output tokens.
Use uninstrumented runs for throughput and the separate shadow audit below
for same-state agreement. The matrix records mismatches and may return exit
2 while retaining the complete comparison.

## Seed projection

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

The rowwise variants are experimental TP2-only FP16 progressive query fallback
ablations with hybrid_tiled, direct_tiled, or direct_fused final rescore. TP1
and the legacy implementation remain unchanged. The existing qualification
and seed geometry checks still apply; no new autotune is introduced.

### Seed comparison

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

The shadow tool accepts `--seed-mode native|rowwise|rowwise_splitk` on a
compatible run. GPU checks exercise seed bounds, invalid IDs, runtime cutoff
and CUDA graph replay. E2E and shadow verification still qualify these
experimental projections.

## Global cutoff

The previous TP2 profile had local Head times of ~1.39 and ~3.71 ms on
ranks 0 and 1 (C=64). Rank 0 spent ~2.34 ms in the final AllGather
while rank 1 spent ~16 us. This suggests an arrival imbalance, not a
2.34 ms intrinsic NCCL transfer.

The fixed-request benchmark mode `direct_fused_global` adds a vector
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
This mode is limited to fixed-request TP2 diagnostics with native seeds.
Ordinary dynamic serving selects the local `direct_fused` mode.

### Rank-wise profiles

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

Run a separate uninstrumented matrix for the two modes:

```bash
python scripts/benchmark_refinement.py \
  --model InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 \
  --tp 2 --tp2-query-optimize \
  --tp2-query-modes direct_fused direct_fused_global \
  --batch-sizes 1 2 4 8 16 32 64 --waves 2 \
  --stock-repeats 1 --speed-repeats 1 --assume-rn \
  --out runs/tp2_global_matrix
```

The comparison CSV adds `gain_vs_direct_fused_pct`. The extra collective
can outweigh saved refinement work, especially at low concurrency. Compare
the per-rank candidate counts before attributing an imbalance to refinement.

## Same-state query shadow

Run the untimed audit on a specific matrix arm directory. It compares
LightHead's actual sampled IDs, global native top-k values, screening mask
and packet against stock vLLM on identical live hidden rows and request RNG
state. Whole-stock bypass/fallback rows are excluded from checked coverage.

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

For a seed projection experiment, use its arm directory and the same audit:

```bash
python scripts/verify_tp2_query_shadow.py \
  --from-run runs/qwen35_tp2_seed_opt/progressive_query_direct_fused_seed_rowwise_splitk \
  --out runs/qwen35_tp2_seed_splitk_shadow --assume-rn

python -m pytest -q tests/test_tp2_seed_rescore.py tests/test_tp2_query_opt_report.py
```

Additional regressions:
`python -m pytest -q tests/test_tp2_query_fallback.py tests/test_tp2_query_opt_report.py`.

## Earlier collective strategy experiments

The following commands use the historical `lighthead evaluate` research
harness and its audit/Native evidence gates. Their `--tp-strategy` flags
control the older communication variants, and do not select the ordinary
query-local serving default. The reported older local_topk family had
approximately 7.6% fallback versus approximately 0.24% with a full wire;
cutoff ties were a plausible cause and required audit counters for confirmation.

| strategy | wire | collective capture | dynamic M with --tp-staggered |
|---|---|---|---|
| full_gather_graph | full certified candidate set | one exact-M graph | yes, replicated scheduler contract |
| support_gather_graph | local kth support incl. ties | one exact-M graph | yes, replicated scheduler contract |
| full_gather | full certified candidate set | eager gather | yes, fixed maximum-M wire |
| support_gather | local kth support incl. ties | eager gather | yes, fixed maximum-M wire |

Full wire removes local top-k truncation; support wire retains cutoff ties
until its capacity overflows. See the [communication proof](../../lighthead/integration/tensor_parallel/PROOF.md)
for all legacy strategies. The old `single_gather` default belonged to
the research harness. The current ordinary serving defaults are listed above.

### Setup and earlier fixed/dynamic comparisons

Use the [container setup](../DEVELOPMENT.md#container-optional) with two GPUs
and the matching vLLM 0.34.0/Humming/PyTorch environment. The legacy smoke
recipes are retained below for reproduction.

Read the [directed bounds proof](../bounds_directed_proof.md) before accepting the RN assumptions.

```bash
export CUDA_VISIBLE_DEVICES=0,1
export HF_HUB_OFFLINE=1 LIGHTHEAD_HF_LOCAL_ONLY=1 USE_LIGHTHEAD=1
export MODEL_ID=JunHowie/Qwen3-8B-GPTQ-Int4
export MODEL="$(python3 -m lighthead.data.model_cache "$MODEL_ID" --local-only)"
python3 -m lighthead gpu-info --tensor-parallel-size 2 --require-conditional
python3 -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m lighthead.integration.tensor_parallel.representative_smoke --batch-sizes 1 2 3 4 8 16
python3 -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m lighthead.integration.tensor_parallel.graph_smoke --batch-sizes 1 2 4 8 16
```

Run the actual model smoke first. The synthetic test is not a model-specific
certificate. Keep the same model, temperature, top-k, top-p, and Marlin
backend for paired comparisons.

```bash
bash scripts/evaluate.sh "$MODEL" runs/rep_smoke --tp 2 --tp-strategy representative \
  --target e2e --metric all --method stock lighthead --batch-sizes 1 \
  --waves 1 --input-len 128 --output-len 64 --tp-capacity 256 --seed 1270000
```

### Fixed C=1: isolate synchronization improvements

All strategies below have the same one-request workload. Use a separate run
root per strategy. Compare the speed row to its own Stock row; audit timing
is not performance. Run graph_smoke before single_gather_graph.

```bash
for strategy in distributed_refinement local_topk single_gather single_gather_graph representative; do
  bash scripts/evaluate.sh "$MODEL" "runs/fixed_${strategy}" \
    --tp 2 --tp-strategy "$strategy" --target e2e --metric all \
    --method stock lighthead --batch-sizes 1 --waves 4 --input-len 128 \
    --output-len 512 --tp-capacity 256 --seed 1270000 || break
done
python3 scripts/report_tp2.py runs/fixed_*
```

Optional `rank0_refinement` comparison needs extra FP16 weights and metadata
on rank 0; not necessary for the primary distributed comparison.

### Matched dynamic M: representative versus single_gather

Both use every exact M=1..C and the same staggered lengths. No GEMM padding.
Start with C=4, then sweep C=1,2,4,8,16. For example C=4 at output-len 512
uses 128/256/384/512 tokens per request, not 512 tokens for all requests.
This tests shrinking batches; it is not a streaming online arrival benchmark.
C=16 has a bigger CUDA Graph memory footprint. Monitor memory and use the same
capacity and memory options for both strategies.

```bash
for strategy in representative single_gather; do
  bash scripts/evaluate.sh "$MODEL" "runs/dynamic_${strategy}" \
    --tp 2 --tp-strategy "$strategy" --tp-staggered --target e2e --metric all \
    --method stock lighthead --batch-sizes 1 2 4 8 16 --waves 4 \
    --input-len 128 --output-len 512 --tp-capacity 1024 --seed 1270000 || break
done
python3 scripts/report_tp2.py runs/dynamic_*
```

The `single_gather_graph` strategy remains fixed-M per process; do not use
`--tp-staggered` with it. Equal-length C>1 measurements are not directly
comparable to staggered measurements. Both audit and speed runs must have
matching strategy, shapes, workload and native evidence. `--metric all`
handles this automatically. `--metric speed` alone requires existing matching
audit evidence. Existing completed evaluations may use `--resume`; move an
incomplete result directory aside before retrying. Do not delete model cache.

### Interpreting the legacy harness results

- Audit: every configured M must have at least 16 audited calls and successful
  certified sparse paths; `audit_bad=0` is mandatory. Compare both ranks' FP16
  bits, containment, filter and token checks. Qualification is conditional on
  arithmetic assumptions, not a general proof for all GPU implementations.
- Generation: `matching_token_positions`, `exact_sequences` vs separate
  Stock generation. C=1 mismatch revokes the evidence. For C>1, same-state
  audit is separate from cross-run output equality; investigate divergences.
- Speed: `tok_s` and ratio to paired Stock, per-wave `waves.csv`, global fast
  and fallback counts, per-M audit coverage, graph placement and additional
  memory. The older harness recorded periodic snapshots including warmup. Recent adaptive-harness counters are measured-wave only; check the source
  version. No TP2 standalone head or TPOT/TTFT measurement
  is implemented in this offline harness.
- Report: `python3 -m lighthead results runs/<name>` and
  `python3 scripts/report_tp2.py runs/<name>`; `comparison.csv`, `rank*.json`,
  and `worker.log` under the per-concurrency result directory provide detail.

The earlier integrated experiment reported CPU testing, including two-process
Gloo transport. CUDA, Triton, Humming, cuBLASLt, NCCL and E2E performance
still require validation on the target hardware for these historical strategies.

### Full/support wire and adaptive graph experiments

```bash
export USE_LIGHTHEAD=1
export HF_HUB_OFFLINE=1 LIGHTHEAD_HF_LOCAL_ONLY=1
export MODEL="$(python3 -m lighthead.data.model_cache JunHowie/Qwen3-8B-GPTQ-Int4 --local-only)"
python3 -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m lighthead.integration.tensor_parallel.adaptive_graph_smoke \
  --batch-sizes 1 2 3 4 8 16 --candidate-capacity 256 --wire-capacity 32
```

Reuse existing rank assets if their manifest and checkpoint digests match,
or build once and share between jobs:

```bash
export ASSET=runs/tp2_qwen3_rank_assets
if [ ! -f "$ASSET/manifest.json" ]; then
  python3 -m lighthead.integration.tensor_parallel.prepare \
    --model "$MODEL" --out "$ASSET"
fi
```

Initial E2E and fair fixed-M comparison:

```bash
bash scripts/evaluate.sh "$MODEL" runs/adaptive_smoke --tp 2 \
  --tp-strategy full_gather_graph --asset "$ASSET" --target e2e --metric all \
  --method stock lighthead --batch-sizes 1 --waves 1 --output-len 64 \
  --tp-capacity 256 --assume-rn
for strategy in single_gather_graph full_gather_graph support_gather_graph distributed_refinement; do
  bash scripts/evaluate.sh "$MODEL" "runs/improved_${strategy}" --tp 2 \
    --tp-strategy "$strategy" --asset "$ASSET" --target e2e --metric all \
    --method stock lighthead --batch-sizes 1 --waves 4 --input-len 128 \
    --output-len 512 --seed 1270000 --tp-capacity 256 --tp-wire-capacity 32 \
    --assume-rn || break
done
python3 scripts/report_tp2.py runs/improved_*
```

Profile separately (not a throughput comparison):

```bash
bash scripts/evaluate.sh "$MODEL" runs/profile_full_graph --tp 2 \
  --tp-strategy full_gather_graph --tp-profile --asset "$ASSET" \
  --target e2e --metric all --method stock lighthead --batch-sizes 1 \
  --waves 2 --output-len 256 --tp-capacity 256 --assume-rn
python3 scripts/report_tp2.py runs/profile_full_graph
```

`readback_wait_host` includes GPU work still in flight, not just CPU sync
 overhead; `graph_gpu` measures GPU span inside the composite capture.
`stock_runner_gpu` includes the entire Stock sample runner, while the graph
span excludes input staging and final runner output construction. Do not
subtract blindly. Fallback spans are separately reported. Profile events
and explicit synchronization perturb performance. External event nodes and NCCL multi-capture require GPU validation; start with the smoke.

Dynamic M test (C=4 before C=8/16):

```bash
bash scripts/evaluate.sh "$MODEL" runs/dynamic_full_graph --tp 2 \
  --tp-strategy full_gather_graph --tp-staggered --asset "$ASSET" \
  --target e2e --metric all --method stock lighthead --batch-sizes 4 \
  --waves 4 --output-len 512 --tp-capacity 512 --assume-rn
python3 scripts/report_tp2.py runs/dynamic_full_graph
```

`full_gather` is the safe alternative for dynamic dispatch without multiple
NCCL graph captures. The multi-M graph fast path relies on replicated
scheduler state; a divergent scheduler in speed could launch mismatched
collectives, so audit checks dispatch and no claim of arbitrary worker
fault tolerance is made. The staggered benchmark decreases M; it is not a
full online arrival workload. CUDA graph memory increases with shape bank.

After picking the fastest wire, tune the Native rescore capacity and residual
CTA count (one parameter at a time). For example `--tp-capacity 128` at M1,
then `--ctas 256`, `512`, `1024`. Every new geometry is freshly qualified.
Don't reuse evidence across strategy/source/shape changes. Normal speed
counters now cover measured waves only; audit must have zero errors and
sufficient per-M certified coverage. C1 paired sequences must match exactly;
for C>1 per-step same-hidden-state audit is authoritative and paired sequence
agreement is reported (native batching can change hidden-state trajectories).

For modern cold/warm startup timing, see
[TP2 startup diagnostics](../DEVELOPMENT.md#tp2-startup-diagnostics).
