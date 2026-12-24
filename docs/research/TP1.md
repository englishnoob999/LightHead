# TP1 research and diagnostics

Use [the plugin guide](../PLUGIN.md) for the ordinary runtime and
[development](../DEVELOPMENT.md) for standard benchmark and correctness
commands. This page records implementation experiments, ablations and
earlier measurements. Actual GPU validation is required for changed
arithmetic, capture geometry or workload.

## Candidate and capacity settings

Production uses INT5 with three residual refinement stages and 32 seeds.
The default TP1 performance path uses directed per-row seed intervals at M>=8. The seed count is a geometry setting, not a request
top-k limit. M=64 with 32 seeds reaches the ordinary 2,048-entry seed-union
limit; speculative targets use a separate 4,096-entry limit up to M=128.

| Captured M | Initial TP1 candidate-capacity hint |
|---|---:|
| 1 | 192 |
| 2 | 256 |
| 3–6 | 384 |
| 7–8 | 512 |
| 9–16 | 1024 |
| 17–32 | 2048 |
| 33–64 | 4096 |

In earlier FP16 TP1 offline fixed-batch runs, M=32 and M=64 were tested.
Extended dynamic serving and TP2 performance still need hardware validation.

Qualification can raise hints to meet seed geometry or disable unavailable
shapes. Use `LIGHTHEAD_SEED_COUNT`, `LIGHTHEAD_PROGRESSIVE_BASE_BITS` (5 by
default) and `LIGHTHEAD_PROGRESSIVE_REFINEMENTS` (3 by default) to run
explicit ablations. The settings have benchmark equivalents.

## Direct token certificate (ordinary FP16)

The earlier exact-logit direct packet required every potential top-k value to
round to one FP16 bit pattern. Real high-M Qwen3.5 traces rejected all 20,561
observed rows although the Native union still ran. The replacement proof
requires only the **same sampled token**, not every logit bit:

* Let `l_i,u_i` be conservative scaled stock-logit bounds; define the possible
  top-k support by `u_i >= kth(l)`. Keep all possible cutoff ties.
* Use vLLM's installed token-ID/seed/position Gumbel helper on both endpoints.
  Accept a candidate only when its lower noised score is strictly greater
  than every other possible top-k candidate's upper noised score.
* At most k-1 other upper bounds may equal or exceed its logit lower bound.
  This guarantees top-k inclusion. For top-p, a strictly highest logit is
  always retained; otherwise lower-bound the cumulative mass of guaranteed
  top-k members that strictly precede the winner plus the winner itself.
  Upper-bound the denominator using all possible top-k members. The existing
  outward FP64 expf/FP32 sum/division/cumsum error allowances certify that
  the ascending prefix probability exceeds 1-p. No uncertain ties are
  counted as preceding the winner.
* Unknown ordering, numerical ambiguity, malformed IDs, capacity overflow
  and unsupported parameters fail closed. Only unresolved queries populate
  the Native union; completed queries have no logit packet. Explicit audits
  and speculative rejection sampling continue to require actual logits.

This is conditional on the same RN accumulation and compact PyTorch filter
contracts as the existing directed proof. CUDA validation is required for
the new kernel and actual throughput; the ideal-real CPU test is a separate
check of the set and prefix logic. Test the native GPU sampler and conditional
graph with `python -m unittest -v lighthead.native.lt_backend.test_cuda_stochastic_token`.
Compare `LIGHTHEAD_TP1_RESCORE_MODE=native` with the default token certificate
using the same serving workload, and inspect `exact_direct_token_rows` and
`exact_native_union_rows` rather than inferring coverage from shape startup.

The next L40S C32 measurement certified 19,602 rows and rescued 725
(96.43% direct); throughput did not materially increase. Row-level
certification does not imply the whole step avoids the old large-capacity
GEMM. If every row failed independently with probability 3.57%, at M32
about 69% of steps would still need some rescue. Instead of changing M
(and risking accumulation-order differences), probe smaller candidate
column capacities against the original M-row stock projection, then select
the smallest freshly qualified bucket that fits the pending union.
A failed optional qualification leaves mandatory seed/final capacities
unchanged. Compare the default to `LIGHTHEAD_TP1_SMALL_NATIVE=0`.

The opt-in `LIGHTHEAD_ORDINARY_TIMING=1` profile reports all-replay and
active-only conditional means, by actual M, captured M and sampler route.
Inspect `ordinary timing` log rows or the `ordinary_timing` array in
serving diagnostics JSON. No timing events or synchronization are added to
normal uninstrumented serving.

## GPU stage profiling

Use the existing `--tp-profile` switch with TP1. It is diagnostic only: CUDA
events and replay-end synchronization change host scheduling, so do not use
the resulting tok/s as normal throughput measurements. The default unprofiled
serving/benchmark path creates no timing events and does not synchronize for
this feature. Example with a fixed-length MoE workload and explicit
qualification buckets:

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 CUDA_VISIBLE_DEVICES=0 python scripts/benchmark_speed.py \
  --model Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 --dtype half --tp 1 \
  --assume-rn --max-m 64 --batch-sizes 1 16 32 64 \
  --head-shapes $(seq 1 16) 24 32 40 48 56 64 \
  --max-model-len 1024 --output-len 128 --warmup-output-len 32 \
  --waves 1 --stock-repeats 1 --speed-repeats 1 --tp-profile \
  --out runs/moe_tp1_profile
python scripts/summarize_tp1_profile.py runs/moe_tp1_profile
python scripts/summarize_tp1_profile.py runs/moe_tp1_profile --by-shape
```

The run writes `profile_summary.csv` (per concurrency, route, repeat and
all_observed totals) and `profile_by_shape.csv` (actual M, capture M and route),
plus per-case diagnostics JSON containing timing distributions. Stock projection
and sampler spans time the real model runner. Captured spans cover coarse,
seed preparation/gather/FP16 GEMM/interval, screening/refinement, validation,
union planning, native rescore, dense head fallback, compact sampling,
candidate rescue, dense sampling and full dense recomputation, as well as
staging and total graph/runner time. Fused screening/refinement is reported as
a single span. Each timing is in microseconds; conditional spans include
dispatch costs even when the branch is not taken. Overlapping spans
(`seed_total_gpu_us`, `screen_refine_gpu_us`, `graph_gpu_us`,
`runner_gpu_us`) must not be summed. `*_samples` columns give the denominator
of each mean; missing timings are blank, not zero. Aggregate means are
sample-weighted; p95 is available only by shape and route.

`actual_rows` excludes padding, `padding_rows` counts extra physical rows,
and candidate statistics exclude dummy rows (packed union counts physical
capture rows). Routes distinguish compact success, compact sampler rescue,
split-tie recomputation, head rejection, sampler rejection and bypasses.
`all_observed` includes stock bypass/prefill sampling invocations, not the
transformer body. The profiler checks captured attempts and compact success
against the normal counters. Both benchmark runs use fixed output lengths by default.
TP1 timed diagnostics currently support fixed-capacity fixed-request graphs,
not speculative or full-head audit execution. TP2 profiling is unchanged.

## Shared workspace and graph memory

With private workspace each captured M owns graph-local scratch buffers. For
Qwen3-8B, four FP32 and two INT32 candidate arrays alone require 24*M*151936 bytes.
Explicit fixed-address scratch sharing is enabled by default for TP1 Lt. Set
`LIGHTHEAD_SHARE_WORKSPACE=0` to restore private scratch, or `=1` to opt in
for the public TP2 collective graph. This shares the six
candidate arrays, seed/final packed weight scratch and cuBLASLt workspace
between serial head replays. Logical shapes, strides, capacity selection and
arithmetic are unchanged. All other graph-private allocations, output tokens,
sampler state and counters remain independent. The restored Lt descriptors are
rechecked using the actual shared gather and workspace addresses.

TP1 pins shared execution to its first live host thread/CUDA stream; other
streams use the original runner. TP2 relies on its existing serialized
collective graph readback. No new GPU wait or per-token allocation is added.
Graph allocator-pool sharing is deliberately not enabled. Shared audit buffers
are only valid until the next shared head execution. The public audit consumes
them before the next replay. Do not use the arena for overlapping replays.

Use `--workspace shared` or `--workspace private` in `benchmark_speed.py`.
`verify_same_state.py --from-run ...` inherits the workspace mode; an explicit
`--workspace` can override it. `summary.csv` records the
maximum per-rank additional allocated/reserved bytes and shared arena bytes;
`startup.json` and `result.json` retain rank-specific values. These are PyTorch
allocator measurements at head initialization, not total GPU memory or actual
KV cache capacity. TP1 offline FP16 E2E tests passed for dynamic M<=16 and fixed M=32/64.
Dynamic serving (including async scheduling), TP2 sharing and BF16 sharing
still require GPU validation.

### Shared-workspace A/B test

Install the package, use the same GPU and model cache, and compare the two
workspace modes with identical workloads and captured shapes. For example:

```bash
for WORKSPACE in private shared; do
  VLLM_ENABLE_V1_MULTIPROCESSING=0 CUDA_VISIBLE_DEVICES=0 \
  python3 scripts/benchmark_speed.py \
    --model JunHowie/Qwen3-8B-GPTQ-Int4 --assume-rn --tp 1 \
    --workspace "$WORKSPACE" --max-m 64 \
    --batch-sizes 1 2 4 8 16 32 64 --fixed-m \
    --max-model-len 1024 --input-len 128 --output-len 128 --waves 2 \
    --out "runs/workspace_${WORKSPACE}"
done
```

Compare `summary.csv` for throughput, E2E agreement and additional allocator
bytes. With a reused engine, the memory figures describe the same initialized
engine for every C, not a per-C allocation. Per-rank details are in each
case's `startup.json` and `result.json`. For a new backend or changes to scratch lifetimes, validate within-run M
changes using a staggered M<=16 workload and `verify_same_state.py --audit-head`. Do not interpret fixed-length tests alone
as proof that the scratch is safe across shape changes. For TP2, use two
GPUs and omit the TP1-only `--audit-head` flag.

### Compact TP1 CUDA graph storage

Ordinary TP1 performance mode defaults to `--graph-memory compact`
(`LIGHTHEAD_GRAPH_MEMORY=compact` for serving). Use `--graph-memory legacy`
to reproduce the previous graph layout. Strict mode defaults to legacy; TP2
and speculative paths keep legacy. Explicit compact on TP1 strict or
`--audit-head` is supported for same-state verification.

Compact mode does not relax head bounds, sampler certificates, tie handling or
the native FP16/BF16 projection. It uses separate, shape-contiguous views of
the fixed-address workspace for raw dense logits, filtered FP32 logits, seed
mask and final mask when `--workspace shared` is enabled. The existing
thread/stream admission guard remains mandatory; sampler tokens, request
state, route counters and graph allocator pools remain private. Do not assume
scratch output from an older replay remains valid after another shape runs.
No shared CUDA graph allocator pool is introduced.

Fixed-request capture consolidates the duplicate dense native sampler
branches for head rejection and sampler rejection/split tie. The candidate
native rescue remains independent, and a split tie still triggers stock
recomputation for the whole batch. Dynamic serving already has a common
dense fallback body. Eager warmup and native recheck cache is reclaimed
only at startup. Compact startup replays all qualified M in different orders,
checks forced fallback projection bits and tokens, and compares repeated
normal replay tokens. Any failed check aborts initialization.

In compact TP1 profiles, `dense_recompute_gpu_us` contains the common dense
head + native sampler conditional, including head rejection; the old
`dense_head_gpu_us` and `dense_sampler_gpu_us` boundaries no longer contain
the full separate dense calls. Compare the total dense fallback spans for
legacy vs compact. Use regular speed runs for throughput comparisons.

For an A/B memory test use the identical command, shapes and workload with
`--graph-memory legacy` and `--graph-memory compact` and different output
directories. `startup.json` records `graph_memory`,
`capture_memory_by_m`, `additional_allocated_bytes`,
`additional_reserved_bytes` and `compact_cross_shape_checked_ms`.
For exact-state audits:

```bash
python scripts/verify_same_state.py --from-run runs/moe_tp1_profile \
  --batch-sizes 1 16 32 64 --assume-rn --audit-head --graph-memory compact \
  --out runs/moe_tp1_compact_audit
```

Startup tests are empirical, not an all-input guarantee; GPU A/B testing
is required before treating the compact layout as validated. Strict retains its legacy layout by default.

### TP1 startup quantization memory pressure

The public TP1 path bounds unused allocator cache during offline weight
fitting, before any persistent LightHead graph capture. It retains the original
512-row batches, FP64 fitting, scale candidates, strict bounds, and stored
quantization payload. A startup-only guard checks device free/allocated/reserved
memory between fitting trials and row chunks; it synchronizes and releases
unused cache only under pressure and at major stage boundaries. The guard does
not change allocator configuration or free live model/graph tensors.
If synchronized reclaim still leaves critically low free memory, startup
fails with the metadata phase instead of retrying allocation indefinitely.

`worker.log` contains `[LightHead] metadata memory` stage snapshots.
`diagnostics.json` / `startup.json` record `metadata_memory` with sampled
peak reserved/allocated bytes, minimum free bytes and reclaim counts. These
are sampled values, not a CUDA allocator global high-water mark. This
change is independent of `--graph-memory compact/legacy` and does not
introduce any decode-time synchronization. Other research constructors and
TP2 retain their existing startup behavior.

### TP1 performance: mixed prefill and active-row graphs

Ordinary fixed-request TP1 performance mode can use LightHead on mixed
prefill/decode steps, including the first output token, when all scheduled
requests satisfy the existing fixed sampling policy. Capture dispatch uses
`input_batch.logits_indices.numel()`, never the number of scheduled transformer
tokens. Existing actual sampler, tensor, request, speculative, and workspace
guards still apply. Unsupported or unqualified steps use Stock. Dynamic
serving already selects its shape from the actual logits rows; its existing
eligibility rules are unchanged. Ordinary fixed-request TP2 now shares the
same mixed-schedule policy and actual-row resolver; TP2 also uses qualified padded M dispatch, with its own collective graph execution. Strict and speculative paths are unchanged.

For padded captures, the staged GPU actual-M scalar gates screening,
refinement, validation, candidate union, rescore packing and compact sampling.
Inactive rows do not contribute candidates, errors or sampler fallback
decisions, even when reusing shared scratch from a larger replay. The coarse
Humming and qualified seed/final GEMMs still use their original fixed capture
shape, as do rare dense fallback operations. Only captures that may actually receive smaller qualified requests use the
active-row variant. Startup probes shrink and grow the actual M on these
existing graphs and compare real-row tokens and dummy candidate counts.
No additional graph captures, decode-time GPU synchronization, or changes to real-row bound arithmetic are introduced.
Performance mode still does not promise bitwise equality to a different
stock GEMM shape. GPU regression tests require CUDA and vLLM.

Both optimizations are enabled by default in ordinary TP1 performance mode.
For standalone serving ablations set `LIGHTHEAD_MIXED_PREFILL=0` (fixed
request policy only) or `LIGHTHEAD_SKIP_PADDING_ROWS=0`. The offline benchmark
instead takes `--no-mixed-prefill` and `--no-skip-padding-rows` because it
sanitizes environment variables. Its fallback summary reports
`mixed_prefill_attempted_steps`, `mixed_prefill_attempted_rows` and
`skipped_padding_rows` (row slots skipped by row-local kernels, not GEMM
rows eliminated). These are LM-head rows, not transformer prefill tokens.

### TP1 performance: bounded query rescue and pruned screening

For ordinary compact-memory TP1 performance captures M >= 16, a valid head
with 1–4 inconclusive top-p certificates and at least one already-certified
row has a separate GPU conditional body. It gathers those queries into
four slots, recomputes full-vocabulary FP16/BF16 logits and calls the same
Native sampler with the corresponding RNG states and positions. Only those
tokens are overwritten. The existing full-batch routes remain for invalid
head/contracts or larger rescue counts. The partial sampler reuses the first
four rows of the dense filter scratch. Its conditional body can still require
additional private capture workspace. No new graph shapes are introduced.

This is a **performance-mode** optimization: changing the dense GEMM and
sort shape can change rounding or tie resolution. Strict mode retains its
original fallback. Check accuracy with same-state verification, not just
independent E2E text comparison.

Fixed-cutoff performance graphs also suppress writes of initial bounds that
are already strictly below the threshold (except seeds and invalid lanes).
Final validation only loads live bounds. Full head audit, snapshot and
dynamic large-K paths retain dense bounds.

Ablations: `--no-tp1-query-rescue` / `LIGHTHEAD_TP1_QUERY_RESCUE=0`;
`--no-tp1-prune-bounds` / `LIGHTHEAD_TP1_PRUNE_BOUNDS=0`. The worker logs enabled
capture shapes. Route 5 means partial dense rescue. `dense_fallback_rows`
counts actual dense queries, `query_saved_rows` counts certified rows spared
by this route, and `query_rescue_steps` counts its invocations.
`full_stock_rows` still counts whole-batch fallback rows.

Run speed first, then separately use `--tp-profile` if stage timing is needed.
```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 CUDA_VISIBLE_DEVICES=0 python scripts/benchmark_speed.py \
  --model Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 \
  --tp 1 --batch-sizes 1 16 32 64 --max-m 64 \
  --head-shapes $(seq 1 16) 32 64 \
  --input-len 128 --output-len 128 --max-model-len 1024 \
  --waves 1 --stock-repeats 1 --speed-repeats 1 --assume-rn \
  --out runs/moe_tp1_query_rescue

CUDA_VISIBLE_DEVICES=0 python scripts/verify_same_state.py \
  --from-run runs/moe_tp1_query_rescue --batch-sizes 16 64 \
  --out runs/moe_tp1_query_rescue_accuracy --assume-rn
```

### Experimental direct fused rescore

TP1 performance mode defaults to the guarded exact row-local path at eligible
M>=16, with Native rescue; see [PLUGIN.md](../PLUGIN.md). The legacy empirical
direct fused experiment remains available through explicit opt-in to direct fused
rescore with `--tp1-rescore-mode direct_fused` or
`LIGHTHEAD_TP1_RESCORE_MODE=direct_fused` for ordinary FP16 progressive
serving. Short candidate lists fuse terminal dot products and compact
output. Longer lists are tiled; all candidates and cutoff ties are kept.
The original native seed GEMM and sampler are reused. An invalid or
over-capacity list triggers the existing full-batch Stock fallback.

Compare both modes on identical workloads (one GPU):

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 CUDA_VISIBLE_DEVICES=0 python scripts/benchmark_refinement.py \
  --model JunHowie/Qwen3-8B-GPTQ-Int4 --tp 1 --tp1-rescore-optimize \
  --batch-sizes 1 16 32 64 --waves 2 --output-len 128 \
  --stock-repeats 2 --speed-repeats 2 --assume-rn \
  --out runs/tp1_direct_fused

CUDA_VISIBLE_DEVICES=0 python scripts/verify_same_state.py \
  --from-run runs/tp1_direct_fused/progressive_direct_fused \
  --out runs/tp1_direct_fused_shadow --assume-rn
```

FP32 reductions may round differently from the native GEMM. Check
same-state token agreement before choosing this experimental mode. The
matrix reports `mean_max_query_candidates` for direct rescore in place
of the packed union metric. In profile runs, `rescore_gpu` includes the
fused or tiled projection and `max_query_candidates_count` records the
maximum row width. Use performance-mode verification without
`--audit-head` for this experiment.

## Coarse screening pilot

To diagnose excessive Gemma 4 (or other TP1) candidate unions, pass
`--tp-profile --tp1-candidate-oracle` to the benchmark. The oracle computes
stock raw logits on the same captured hidden states **after** all GPU timing
events. It records the true raw and transformed top-k unions (including
cutoff ties), exact seed cutoff, seed lower-bound cutoff, widened cutoff,
actual packed union, capacity overflow and validation flags. Intermediate
union counts include the unconditional seeds. Unqualified/domain-invalid
inputs are counted as skipped, not silently interpreted as candidate counts.
Read `candidate_oracle.csv` for the per-actual-M/route means. This is an
untimed diagnostic of candidate quality; the extra dense work may perturb
subsequent scheduling/cache state. Do not use its throughput to rank kernels.


### Gemma 4 coarse screening ablations

The candidate oracle found nearly ideal seed selection and negligible softcap
widening, but many excess candidates from the residual interval. Compare
`--progressive-base-bits 7` (INT7 with the existing three sign refinements)
and `--split-int8-high-bits 8` (direct INT8, no residual pass) against default
INT5. INT6/7 with three residual planes also supports ordinary TP2. BF16 direct INT8 uses BF16 Humming scales,
both exact and rounded dequantization envelopes, the same BF16 outward
residual allowance and raw-domain softcap proof; BF16 split low digits,
and speculative direct INT8 are not enabled for BF16.
Retain the default capacity, seed count, and sampling policy for comparison.
Use ordinary unprofiled benchmarks for tok/s and then the candidate oracle
separately if needed. These are experimental ablations, not a new default
or GPU-validated speedup claim.

### Sampled coarse-setting pilot

The standalone pilot loads one **stock** vLLM engine and collects a few real
decode hidden-state batches per requested M. It computes native raw logits
once per batch, includes their exact top-score/softcap cutoff IDs in a census
stratum, and draws a uniform vocabulary sample from the complement. It fits
the regular LightHead metadata only on that shared panel, once per width,
and reads successive screening snapshots from INT5/6/7 (one, two, three
residual planes) and direct INT8. The pilot uses Torch native-16-bit seed GEMM,
not production Native Lt qualification. It allocates no production Head graphs.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/select_coarse.py \
  --model InfiniCloud/gemma-4-26B-A4B-it-GPTQ-INT4-G64 \
  --dtype bfloat16 --batch-sizes 1 16 --steps-per-shape 4 \
  --sample-vocab 8192 --assume-rn --out runs/gemma4_pilot
cat runs/gemma4_pilot/pilot_summary.csv
cat runs/gemma4_pilot/recommendation.json
```

`--sample-vocab` is the random complement sample size, not the total panel;
the exact top-score stratum and at most 127 alignment rows are additional.
`--seed-panel-k` (default 64) sets the raw top-score stratum per query.
`--max-forced-vocab` puts a ceiling on the additional stratum. All requested
shapes must yield the requested real decode batches; no fabricated hidden
states. Pilot time includes fitting, but is not a throughput measurement.
Per-batch and per-M reports distinguish actual sampled candidates, estimated
full-vocabulary union, approximate Wilson upper estimate, heuristic costs and
validation flags. Union estimation uses a single per-vocabulary-ID indicator,
not a sum over queries. The projected counts and Wilson limits are NOT runtime
certificates: a sampled seed selection and fitted residual diagonal differ
from a full vocabulary fit, and few prompts cannot establish a fallback rate.
An invalid sampled variant is excluded; the best per M and the equal-M-weight
global ranking use a byte/traffic cost model with explicit heuristic multipliers
(`--refine-multiplier`, `--uncertain-penalty`), not calibrated GPU elapsed time.
The report includes executable benchmark flags. A score >= 1 does not predict
a head gain in this model. Use the same requested shapes in speed evaluations,
then same-state verification. For further evidence, increase the number of
pilot batches/sample rows. Do not enable a new default based only on this pilot.

Progressive depths are selectable for ordinary TP1 using
`--progressive-base-bits 5|6|7 --progressive-refinements 1|2|3`
(individual arguments require one numeric value each). Serving uses
`LIGHTHEAD_PROGRESSIVE_BASE_BITS` and `LIGHTHEAD_PROGRESSIVE_REFINEMENTS`.
One residual uses the existing single-plane traversal; two and three use the
existing fused traversal. Default INT5/3, native qualification, outward
bounds, and fallback remain unchanged. Only the selected variant need be
constructed in the actual benchmark/server. The one/two-plane live paths
and pilot require real GPU validation.

## Historical TP1 results

These observations came from earlier versions of the reference profile,
sometimes with different workspace or multiprocessing settings. The
[published three-arm results](../DEVELOPMENT.md#reported-tp1-results) are
documented with the current benchmark guide.

### Earlier private-workspace results

The earlier private-workspace README table reported a TP1 speed-mode experiment with
`VLLM_ENABLE_V1_MULTIPROCESSING=0` and Batch Invariance disabled. The fast
cuBLASLt path and dynamic capacity selection are retained. The reported
command used the same core workload settings, with three requested Vanilla and
LightHead repeats. All displayed LightHead runs matched Vanilla run 1.

| C | Repeat | Vanilla tok/s | LightHead tok/s | Gain | Token agreement | Exact texts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 123.57 | 141.35 | +14.38% | 100.00% | 4/4 |
| 1 | 2 | 123.57 | 141.56 | +14.55% | 100.00% | 4/4 |
| 1 | 3 | 123.57 | 141.28 | +14.33% | 100.00% | 4/4 |
| 2 | 1 | 181.14 | 210.46 | +16.18% | 100.00% | 8/8 |
| 2 | 2 | 181.14 | 210.94 | +16.45% | 100.00% | 8/8 |
| 2 | 3 | 181.14 | 210.59 | +16.25% | 100.00% | 8/8 |
| 4 | 1 | 296.02 | 345.80 | +16.82% | 100.00% | 16/16 |
| 4 | 2 | 296.02 | 346.40 | +17.02% | 100.00% | 16/16 |
| 4 | 3 | 296.02 | 345.82 | +16.82% | 100.00% | 16/16 |
| 8 | 1 | 520.71 | 608.87 | +16.93% | 100.00% | 32/32 |
| 8 | 2 | 520.71 | 609.98 | +17.14% | 100.00% | 32/32 |
| 8 | 3 | 520.71 | 609.16 | +16.99% | 100.00% | 32/32 |
| 16 | 1 | 935.26 | 1094.54 | +17.03% | 100.00% | 64/64 |
| 16 | 2 | 935.26 | 1095.20 | +17.10% | 100.00% | 64/64 |
| 16 | 3 | 935.26 | 1093.77 | +16.95% | 100.00% | 64/64 |

All 15 displayed comparisons matched, totaling 372/372 exact sequences
(counting repeated workloads). The earlier README throughput was the arithmetic mean of
three displayed LightHead rates per C, with gain computed from the mean and
first Vanilla rate; rounding can differ slightly from the displayed per-run
gains. The maximum individual reported gain is +17.14%. The supplied table
does not show the separate Vanilla repeat comparisons, full manifests, or logs.
This is observed E2E agreement, not a universal determinism guarantee.

### Default shared-workspace TP1 results

Three timed repeats per C under the same dynamic reference settings as above,
using shared workspace. The previous README reported the mean shared rates.
All 372/372 sequences matched the first Vanilla run; the private comparison
also matched 372/372 sequences. These E2E results are separate from the earlier
private-workspace same-state audit.

| C | Shared Vanilla tok/s | Shared LightHead tok/s (three repeats) | Private LightHead tok/s (three repeats) |
|---:|---:|---|---|
| 1 | 123.55 | 141.08, 141.17, 141.27 | 141.30, 141.49, 141.18 |
| 2 | 181.23 | 210.25, 210.24, 210.27 | 210.47, 210.70, 210.35 |
| 4 | 295.84 | 346.12, 345.73, 345.65 | 345.65, 346.21, 345.76 |
| 8 | 517.92 | 609.20, 608.82, 608.72 | 609.10, 609.52, 608.99 |
| 16 | 930.82 | 1094.88, 1094.28, 1094.06 | 1095.29, 1094.96, 1094.71 |

The reported rates are rounded terminal outputs, not raw CSV values.

A separate fixed-M test (C=1,2,4,8,16,32,64; 128 output tokens, two waves,
max M=64) matched all 32,512 token positions in each workspace mode.
Additional allocated bytes: 3,671,598,080 private vs 3,408,617,984 shared;
additional reserved bytes: 10,653,532,160 vs 9,181,331,456. These are allocator
measurements for the initialized engine, not measured KV cache savings.

### Earlier experiments with multiprocessing enabled

The previous README table reported single-run speed-mode measurements and
separate same-state verification of their saved workload. The independently
generated token/text results from those timed runs were:

| C | Token agreement | Exact texts |
|---:|---:|---:|
| 1 | 100.00% | 4/4 |
| 2 | 100.00% | 8/8 |
| 4 | 100.00% | 16/16 |
| 8 | 98.44% | 30/32 |
| 16 | 100.00% | 64/64 |

A subsequent reported five-repeat speed-mode measurement yielded the following
results. Each row compares against the same first Vanilla baseline for its C.
These measurements are separate from the earlier single-run speed results;
they are not additional same-state verification runs.

| C | Repeat | Vanilla tok/s | LightHead tok/s | Gain | Token agreement | Exact texts |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 | 517.41 | 593.74 | +14.75% | 96.72% | 31/32 |
| 8 | 2 | 517.41 | 592.17 | +14.45% | 99.67% | 31/32 |
| 8 | 3 | 517.41 | 592.87 | +14.58% | 100.00% | 32/32 |
| 8 | 4 | 517.41 | 593.45 | +14.69% | 100.00% | 32/32 |
| 8 | 5 | 517.41 | 591.68 | +14.35% | 100.00% | 32/32 |
| 16 | 1 | 934.17 | 1070.43 | +14.59% | 96.82% | 59/64 |
| 16 | 2 | 934.17 | 1068.45 | +14.37% | 98.01% | 61/64 |
| 16 | 3 | 934.17 | 1069.92 | +14.53% | 98.01% | 61/64 |
| 16 | 4 | 934.17 | 1070.91 | +14.64% | 98.01% | 61/64 |
| 16 | 5 | 934.17 | 1068.15 | +14.34% | 97.89% | 62/64 |

Mean reported gain: +14.56% (C=8), +14.49% (C=16). Exact text agreement
across the five repeats: 158/160 (98.75%) and 304/320 (95.00%), respectively.
These comparisons share a baseline and are not independent statistical trials.
The supplied repeat table does not establish Vanilla-to-Vanilla repeatability
or the cause of any first divergence. Full run manifests and logs were not
provided with these reported results.

The separate speed-mode same-state run with `--audit-head` reported:

| C | Matched/checked tokens | Fast tokens | Exact sequences | Audit |
|---:|---:|---:|---:|---|
| 1 | 2048/2048 | 2041 | 4/4 | PASS |
| 2 | 3072/3072 | 3058 | 8/8 | PASS |
| 4 | 5120/5120 | 5083 | 16/16 | PASS |
| 8 | 9216/9216 | 9111 | 32/32 | PASS |
| 16 | 17408/17408 | 17204 | 64/64 | PASS |
| Total | 36864/36864 | 36497 | 124/124 | PASS |

This is observed same-input numerical and sampling evidence, not a guarantee
of independent E2E text equality. The two evaluations address different properties.

## Legacy research tools

`lighthead evaluate` supports independent quantization ablations:

```bash
lighthead evaluate MODEL runs/int3-l4 --target head --method lighthead stock \
  --assume-rn --base-bits 3 --quant-objective l4 --no-activation-weighting
```

- `--base-bits {3,4,5,6,7}` selects the base bit width. `--residual-stages {2,3}` selects the number of 1-bit refinements.
- `--quant-objective {l2,l3,l4,maxabs}` selects the base-scale fitting objective. `--no-activation-weighting` uses a uniform fitting proxy in place of RMSNorm weights. `--no-diagonal-scaling` uses the identity diagonal in the screening bound.
- Runtime screening uses L2. Historical Hölder diagnostics are retained in the numerical tests.

The standalone `lighthead evaluate --target head` command retains the native head
and quantization research workflow. The old E2E audit/profile, HTTP benchmark
and profile launcher have been retired. Use the current
[benchmark and same-state verification scripts](../DEVELOPMENT.md) for E2E
evaluation. The original recipes and evidence requirements are preserved in
the [previous TP1 research notes](https://github.com/englishnoob999/LightHead/blob/e44dd99e6ee380620baca48206f57b5bc35ead63/docs/research/TP1.md#legacy-research-tools).
