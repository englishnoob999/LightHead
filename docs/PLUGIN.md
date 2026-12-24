# Using LightHead

LightHead is an opt-in plugin for the regular vLLM server. It accelerates the
language model output projection using progressive low-bit screening, native
16-bit recomputation and fallback. See [model compatibility](MODELS.md) for
supported heads, [development](DEVELOPMENT.md) for reproducible measurements,
and the [technical report](TECHNICAL_REPORT.md) for the numerical contract.

## Installation and serving

Install in a compatible CUDA environment with vLLM, PyTorch with conditional
CUDA graph support, Triton, Humming Native, CUDA headers and a C++ compiler.

```bash
pip install --no-deps -e .
USE_LIGHTHEAD=1 vllm serve JunHowie/Qwen3-8B-GPTQ-Int4 \
  --dtype half --max-num-seqs 16
```

For ordinary TP2, expose two matching GPUs and add `--tensor-parallel-size 2`.
Hugging Face model IDs use the standard cache, and local checkpoints also work.
Use vLLM's default dtype and linear backend unless the checkpoint requires a
specific override. Remote checkpoint Python code requires explicit
`--trust-remote-code`. If `VLLM_PLUGINS` is already set, include `lighthead`.

`USE_LIGHTHEAD=1` enables the plugin and accepts the arithmetic assumptions
behind candidate screening. Disable it with `USE_LIGHTHEAD=0` or exclude
`lighthead` from `VLLM_PLUGINS`, then restart the server.

## Request eligibility and fallback

- FP16 and experimental BF16 heads use the original loaded 16-bit weights.
  The performance path qualifies the runner API and actual projection.
- Greedy and finite positive top-k sampling (including top-p, mixed request
  parameters and vLLM-generated seeds) can be accelerated when certificates
  and candidate capacity permit. Stochastic requests with unlimited top-k
  (for example top-p only) use stock vLLM.
- Unsupported logits processors, extreme temperatures, unqualified shapes,
  incompatible sampler requests and invalid data take the stock route.
- TP1 can rescue an inconclusive compact sampler with retained logits or
  recompute the full head inside the CUDA graph. TP2 uses a collective route
  decision and can rescue individual queries or fall back to the original runner.
- Ordinary serving supports TP1 and TP2. TP1 automatically attempts exact
  row-local direct rescore at M>=16 for qualified FP16 heads without softcap;
  unresolved rows use the original qualified Native union. TP2 uses `direct_fused` query-local
  fallback by default. Its compact sampler requires matching GPU/sampler
  contracts and exactly two world ranks.
- The plugin leaves ordinary scheduler, prefix caching, async scheduling,
  batch sharding and global sampler selection intact. Their combined dynamic
  behavior still needs GPU validation with LightHead.

```bash
curl -sS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"JunHowie/Qwen3-8B-GPTQ-Int4","prompt":"Explain GPU memory bandwidth.","max_tokens":128,"temperature":0.8,"top_k":40,"top_p":0.9}'
```

Check for `[LightHead] TP1 ready M=...` or
`[LightHead] TP2 rank=... ready M=...`. A ready log confirms initialization;
measure fast-path coverage to establish actual acceleration. See
[verification and result interpretation](DEVELOPMENT.md#benchmark-results).

### TP1 row-local rescore and seeds

`LIGHTHEAD_TP1_RESCORE_MODE=auto` (default) uses a row-local **token
certificate** for eligible ordinary FP16 M>=16. The candidate intervals are
scaled by the installed temperature kernel. The same token-keyed vLLM Gumbel
noise is applied to both endpoints. A token is returned directly only if
it is guaranteed to survive top-k/top-p and its lower noised score strictly
beats every other possible top-k member's upper score. Ambiguous rows use
the independently qualified Native union, not approximate logits. If union
or sampler certification fails, the existing full-Stock fallback remains.

This certifies token identity subject to the existing native FP32 accumulation
and finite-precision compact PyTorch-filter assumptions; it does not certify
retained logit bits or speculative acceptance probabilities. Logprobs and
explicit full-head audits do not use this token-only route. Softcap, BF16,
strict mode, unqualified Native signatures, and small M retain the Native
route. An unsuccessful capture or startup token/support probe retries Native.
Set `LIGHTHEAD_TP1_RESCORE_MODE=native` to disable the direct attempt, or
`direct_exact` to reproduce the previous exact-logit packet experiment.
`direct_token` enables the new token certificate on explicitly selected
eligible shapes, including small M. Ordinary diagnostic output lists
`direct_token_ms`, `exact_direct_token_rows` and `exact_native_union_rows`;
the old packet experiment retains `exact_direct_head_rows`.

Ordinary token-only rescue also probes smaller Native column capacities
(64/128/256) at startup. It selects the smallest freshly qualified capacity
that covers the unresolved candidate union. The original M and the opaque
stock algorithm are unchanged; this is not a different small-M GEMM. Failure
to qualify a smaller capacity or capture its branch retains the full-capacity
rescue. Set `LIGHTHEAD_TP1_SMALL_NATIVE=0` for a matched full-capacity ablation.
The ready log lists `Native rescue capacities`. Diagnostic counters
`exact_native_small_steps`, `exact_native_full_steps`,
`exact_native_no_rescue_steps`, `exact_native_small_rows` and
`exact_native_capacity_sum` report actual physical capacity selection.

For a separate serving profile, start with `LIGHTHEAD_ORDINARY_TIMING=1`
and optionally `LIGHTHEAD_ORDINARY_TIMING_EVERY=16`. Root CUDA Graph events
measure screen, direct certificate, unresolved union, small/large Native
rescue, sampler and total graph time. Screening is further broken down into
`coarse_us` (permutation and coarse projection), `seed_us` (norms, selection
and seed rescoring), `initial_bounds_us`, `refine_us`, and `validate_us`.
A fused initial/refinement kernel reports `initial_refine_us` instead.
Initial and terminal candidate counts per active row are reported separately
from time (as `candidate_means` in diagnostic JSON). The timing spans include
conditional dispatch overhead; active-only rescue means are also reported. The profiler synchronizes
only sampled replays; do not treat this diagnostic run as production throughput.
When disabled, it allocates no timing events and performs no host waits.

Two additional ordinary TP1 diagnostics (disabled by default):
- `LIGHTHEAD_SEED_COMPARE=1`: samples live hidden states, then replays
  isolated screening graphs for S=32,48,64 by default (override with
  `LIGHTHEAD_SEED_COMPARE_COUNTS=20,24,28,32`) with identical cached coarse
  logits, sampling K and active M. The reported `screen_us` excludes the
  common coarse GEMM, but includes norm, seed rescoring, initial bounds,
  refinement and validation. Candidate counts include and exclude seeds.
  The sampling controls are `LIGHTHEAD_SEED_COMPARE_MIN_M` (16),
  `LIGHTHEAD_SEED_COMPARE_EVERY` (128), `LIGHTHEAD_SEED_COMPARE_LIMIT`
  (4 samples per actual/capture M pair) and `LIGHTHEAD_SEED_COMPARE_REPEATS` (3).
  It requires all K to fit the smallest selected seed count and uses directed
  seeds with a separate scratch arena.
- `LIGHTHEAD_INITIAL_TOKEN_DIAGNOSTIC=1`: uses the existing strict stochastic
  token certificate at the initial candidate-list stage (before refinement)
  on ordinary FP16, no-softcap, unfused paths. It reads all emitted candidates
  and the certified seed endpoints. Rows exceeding the packet capacity or
  failing validation remain unproved in the denominator. It does not skip
  refinement or change production tokens. `LIGHTHEAD_INITIAL_TOKEN_CAP`
  defaults to 4096 and `LIGHTHEAD_INITIAL_TOKEN_MIN_M` to 16. The diagnostic
  records actual rows, packed/valid rows, overflow, proved tokens and
  disagreement with the final live token; this is not a separate Stock audit.
  An unsupported diagnostic capture retries the unchanged serving graph.

The serving diagnostics JSON contains `seed_comparison` and
`initial_token_certificate` under `loaded.lighthead_runtime`; the matching
log labels are `seed compare` and `initial token certificate`.
These experimental probes measure opportunity, not end-to-end throughput.
Disable both when benchmarking production speed.
For TP1 performance mode, `LIGHTHEAD_SEED_MODE=auto` uses row-local outward
seed dot intervals at M>=8 instead of constructing a cross-query seed GEMM.
The seed cutoff is a kth lower interval bound, not an approximate score.
The final projection re-evaluates retained values or certifies the sampled token.
Native seed values are retained for M=1, strict/audit, and the legacy
point-value direct-fused route (including the speculative qualified variant).
The experimental TP2 rowwise seed controls remain independent.
Set `LIGHTHEAD_SEED_MODE=native` for the old seed GEMM.
Offline options are `--tp1-rescore-mode native` and `--seed-mode native`.

### Screening intermediate storage

TP1 and TP2, with or without speculative decoding, share native-16-bit storage
for the rounded L/U endpoints. These values were already rounded to FP16/BF16
by the proof kernels; storing and widening them is lossless. ZL/ZH partial
accumulator bounds, directed arithmetic, thresholds and norms remain FP32.
Set `LIGHTHEAD_BOUNDS_FP32=1` before startup to compare the old FP32 L/U storage.

The final mask is now constructed sparsely from the validated seed set and
terminal survivor list instead of scanning every vocabulary bound again.
The initial scan writes the seed mask as a side effect. Since each successive
upper interval endpoint is nonincreasing and the final cutoff is fixed during
refinement, no removed token can become eligible again. The sparse pass
checks each terminal ID, its finite intersected bounds, cutoff membership,
seed exclusion and uniqueness (a per-row atomic bitset detects duplicates).
Counts of unique insertions are checked against the existing seed/list
accounting. Malformed rows retain the original Stock fallback. Dynamic large-K
screening rebuilds its list when the cutoff changes. Snapshots/full audit retain
the independent dense scan; set `LIGHTHEAD_SCREEN_MASK_SCAN=1` to compare.
With sparse validation enabled, live TP1/TP2 serving (ordinary and
speculative) also stores initial bounds only for seeds and emitted
candidates. Arithmetic, thresholds and candidate lists are unchanged.
Large-K re-emission and dense diagnostic/audit paths retain complete
interval stores. Set `LIGHTHEAD_INITIAL_BOUNDS_DENSE=1` to compare only
this optimization against the previous dense-store path.

For the live sparse screening path at captured M>=16, residual group norm
metadata and per-query activation group norms can be quantized upward to
nonnegative INT8 with binary power-of-two row scales. A tiled INT8 Tensor
Core dot uses exact INT32 accumulation; padded K<=1024 keeps its conversion
to FP32 exact. Directed rescaling and a rational rounding allowance bound
the original upward FP32 group dot. The wider initial interval can admit
extra candidates, but cannot exclude any previously eligible candidate.
The tiled kernel fuses interval evaluation, sparse bound stores and
candidate-list emission. The original full-precision initial scan is
retained for small M, dense audits, dynamic large-K re-emission, and the
separate fused split-INT8 experimental variant. Model weights, logits and
final sampling are unchanged. Set `LIGHTHEAD_NORM_INT8=0` before startup
for an A/B comparison against the original FP32 group-dot kernel.
Speculative timing additionally reports initial and terminal candidates per row.


## Performance and strict modes

| Mode | Ordinary TP1 | Ordinary TP2 | Speculative serving |
|---|---|---|---|
| `performance` (default) | Smallest qualified capture that fits | Smallest qualified capture that fits | Guarded exact-M paths |
| `strict` | Independently qualified exact-M graphs | Stock vLLM | Stock vLLM |

M is the number of logits rows vLLM gathers for sampling, including mixed
prefill/decode and any speculative verification rows. Ordinary serving
defaults to a maximum M of 16 (or the smaller engine limit). To use larger
batches, set `LIGHTHEAD_MAX_M=64` with `--max-num-seqs 64`. Default captures are
1–16, 32, 64 and the configured maximum within the limit.
Ordinary fixed-request performance mode enables mixed prefill/decode on both
TP1 and TP2, with the same scheduling and sampler guards. Both use the
same qualified padded capture dispatch. To disable mixed scheduling
for an offline benchmark, pass `--no-mixed-prefill`.

For ordinary TP1 and TP2, intermediate actual M can use a larger qualified graph without
adding scheduler requests or KV-cache entries. For example, M=21 can use
the M=32 capture. In TP2 the collective uses the qualified bucket size;
only real rows are emitted or counted. The query-local path skips dummy
screening and rescue rows; coarse/seed GEMMs still use the bucket size.
Strict and speculative routes retain exact-M dispatch.

For a tighter graph-memory budget, set
`LIGHTHEAD_BATCH_SIZES=1,2,4,8,16,32,64` with a compatible maximum.
Additional exact captures increase startup work and VRAM. Missing capture
shapes or failed qualifications use stock.

FP16/BF16 rounding can differ across GEMM shapes. Performance mode does not
guarantee bitwise equality to the unpadded stock projection. Strict mode
retains the exact-shape numerical contract. Native qualification and observed
sequence agreement remain finite empirical evidence. For detailed
same-input checks, use [same-state verification](DEVELOPMENT.md#correctness-diagnostics).

## Speculative decoding (experimental)

Use vLLM's regular `--speculative-config` with standard rejection sampling.
On TP1 FP16, LightHead's default speculative target route supports stochastic
verification with positive temperature and finite top-k (up to 20 by default),
including top-p. The sparse head retains every possible top-k logit and uses a
compact cutoff certificate. Target rows are certified independently, with
a bounded small-M dense rescue for failed rows. If the rescue shape is not
qualified against the installed stock top-k support (including cutoff ties)
or the failures exceed its
capacity, the original M-row dense head supplies only the remaining rows.
Candidate-union overflow can be retried in two independent groups. Startup
checks include mixed sparse/dense output and the native sampling filter.
Set `LIGHTHEAD_SPEC_TARGET_ROW_RESCUE=0` to compare the original batch-wide
fallback route.
The TP1 performance path now retains the certified finite top-k support in
compact packets. Temperature and top-p filtering are applied before a token-ID
keyed draw. The installed native top-k cutoff tie policy is probed: PyTorch
retains all cutoff ties; a qualified exact-K Triton backend keeps the lowest
original token IDs at a split cutoff, before computing top-p. Unknown tie
semantics or ambiguous top-p decisions use native fallback. The raw candidate
packet still retains every cutoff tie for qualification and shadow checks.
For standard one-hot (greedy) draft proposals, one
compact verifier kernel computes each target row's probability-ratio acceptance
and residual/bonus draw, then a prefix kernel produces the accepted sequence.
An acceptance near the FP32 reduction boundary or an inconclusive top-p
certificate can reuse the already certified raw candidate packet. The
sampler-only rescue expands up to eight rows at their original vocabulary
IDs and calls upstream filtering/rejection with the original seeds and
positions, without recomputing the LM head. Unproven head rows, overflowing
packets and ambiguous split ties still use dense rescue. The acceptance
uncertainty margin is conservative empirical rather than a proof of CUDA
transcendental arithmetic. Set `LIGHTHEAD_SPEC_CANDIDATE_RESCUE=0` to disable
candidate reuse; the graph counters distinguish `sampler_rescue` from
`dense_rescue`. Unsupported adaptive,
block, synthetic, probabilistic-draft, or watermarking modes stay native.
No full-vocabulary logits are materialized for a certified row in the timed
compact path. Optional shadow mode materializes the actual compact filtered
support and compares both distributions and sampled output against native.

For M>=16, the FP16 stochastic target also tries the ordinary direct-fused
performance rescore: reuse Native seed values and fuse short-list or tiled
FP32 terminal dot products with packing. Row-local malformed or overflow
packets fall back to the Native union, and the existing sampling certificate
checks complete membership and cutoff ties. As with ordinary direct-fused
performance mode, terminal FP16 rounding is empirically qualified against
the stock top-k support and native filtered distribution; it is not an
all-input bitwise proof. Set `LIGHTHEAD_SPEC_STOCH_DIRECT=exact` for outward
interval equality on all potentially surviving top-k values (more conservative);
`LIGHTHEAD_SPEC_STOCH_DIRECT=0` disables the direct attempt;
`LIGHTHEAD_SPEC_COMPACT=0` retains the previous native-rejection route.
Startup failures retry the previous qualified path and report the reason.
Greedy EAGLE draft generation remains independent.

To diagnose GPU time rather than report throughput, set
`LIGHTHEAD_SPEC_TIMING=1` (optionally `LIGHTHEAD_SPEC_TIMING_EVERY=32`).
The sampled same-hidden-state A/B probe logs cumulative paired mean microseconds
for the accelerated target and the native LM head + rejection sampler,
with captured graph spans for screening, direct candidate rescore, Native union,
sampler-only rescue and dense rescue. Eligible greedy draft steps are also compared to native.
The diagnostic performs extra native work and synchronizes sampled events;
do not use throughput from this run as a benchmark. Run shadow separately.


For the previous optimized all-greedy target route, set
`LIGHTHEAD_SPEC_TARGET_SAMPLING=greedy`. Unsupported processors, grammar masks,
logprob requests, probabilistic draft caches, or unbounded top-k use stock.
TP>=2 speculative targets retain the existing greedy-only support. `LIGHTHEAD_BATCH_SIZES` counts **logits rows** for target verification,
including rows from prefill requests in the same step. For example, two requests
with four drafts each need an M=10 path. Eligible greedy steps before the first
draft is available can also use the target path. Performance mode can dispatch
intermediate M to a larger qualified graph on TP1 and TP2. Exact M takes
priority; a padded graph replicates an active row and slices the output to
the real M. Each additional mapping is admitted after actual-M vs padded-M
native bitwise projection and greedy replay probes. This is empirical
cross-shape qualification, not a guarantee of identical GEMM order for all
inputs. Failed mappings use stock. Set `LIGHTHEAD_SPEC_PAD_M=0` to disable.

With `LIGHTHEAD_SPEC_TARGET_SAMPLING=greedy`, the TP1 FP16 token-only route first certifies the
argmax from the existing directed intervals. Ambiguous rows receive indexed
dot products with outward bounds; this does not assume a direct dot rounds
identically to the stock GEMM. Remaining valid rows can use a Native-qualified
compact rescue, and only unresolved rows require the original dense head and
stock reduction. Dense fallback still runs the full original capture shape to
preserve the qualified arithmetic. The target's M=1 path retains its existing
single-query Native route by default.

The mapped EAGLE draft uses an independent, smaller seed set (8 by default,
bounded by the configured seed count) and rowwise indexed seed projection.
The interval shortcut fuses candidate reduction and target-ID tie handling
without materializing a compact logits matrix or recomputing logits for
already-certified rows. Set `LIGHTHEAD_SPEC_DRAFT_MODE=native` or
`LIGHTHEAD_SPEC_TARGET_MODE=native` to compare with the original union route.
The optional `LIGHTHEAD_ROW_FALLBACK=1` applies to the Native target route.

Set `LIGHTHEAD_SPEC_DRAFT=1` to qualify the greedy draft LM head from its own
weights on TP1. The draft path counts one row per proposal request. It supports
standalone `draft_model` checkpoints with the reviewed model/head layouts and
the native `Eagle3LlamaForCausalLM` implementation with a compatible vLLM sampling API. The EAGLE-3
path selects the best certified candidate directly in the target vocabulary,
including ties in target-token order. A failed certificate calls the original
EAGLE-3 projection and greedy sampler. Probabilistic drafts, local argmax
reduction, acceptance estimation, and unsupported layouts use the vLLM path.

Select PIECEWISE CUDA graphs to run the draft sampler outside vLLM's full
draft graph while keeping LightHead's own head graphs. `--enforce-eager` is
also available for a smoke test. With full vLLM draft graph replay, vLLM runs
the original draft projection inside its graph.

For TP=2 or higher, use `--dtype half --tensor-parallel-size N` with a target
and draft combination that vLLM supports at the chosen TP size. LightHead
accelerates the greedy target head with standard rejection sampling, fixed
draft allocation, and vLLM's default unsharded sampler. Each rank sends its
best certified token per logits row. Physical vocabulary padding is excluded
from the candidates. If any shard fails the certificate, all ranks use the
original projection. Successful steps verify the exchanged token IDs directly.
The draft head uses vLLM. Look for
`[LightHead] TP<N> speculative target accelerated` on the first successful live
step. `LIGHTHEAD_BATCH_SIZES` still counts target logits rows. The standard
LightHead sampling path for serving without speculation supports TP1 and TP2.

To try larger TP speculative target shapes, set `LIGHTHEAD_MAX_M=512` and
optionally `LIGHTHEAD_BATCH_SIZES=128,256,512`. Each seed GEMM retains the original
`M` with at most 4096 gathered weight rows. The larger shapes require both the
Native descriptor checks and directed intervals that certify the selected FP16
logits. Candidate overflow or an inconclusive interval uses stock. The default
remains capped at 128, and the larger shapes need additional graph workspace.

```bash
export CUDA_VISIBLE_DEVICES=0
export USE_LIGHTHEAD=1
export LIGHTHEAD_SPEC_DRAFT=1

vllm serve Qwen/Qwen3-8B --dtype half --tensor-parallel-size 1 \
  --max-model-len 2048 --max-num-seqs 1 \
  --compilation-config '{"cudagraph_mode":"PIECEWISE"}' \
  --speculative-config '{"method":"eagle3","model":"RedHatAI/Qwen3-8B-speculator.eagle3","num_speculative_tokens":3,"draft_sample_method":"greedy","rejection_sample_method":"standard"}'
```

The example sets vLLM's context limit to 2048 tokens. Adjust `--max-model-len`
for your workload.

For GPU validation, compare generated token IDs and vLLM draft acceptance
metrics for the same prompts with LightHead off, with its target path enabled,
and with both paths enabled. Keep the vLLM graph mode fixed for that comparison.
Use `temperature: 0` and `chat_template_kwargs: {"enable_thinking": false}`
for the greedy-target ablation. For the default stochastic target use
`temperature: 0.6, top_k: 20, top_p: 0.95` and leave the draft method greedy.
Check `[LightHead] TP1 speculative target_sampling replay` and `draft replay`
logs to confirm live execution. Enable `LIGHTHEAD_SPEC_TARGET_SHADOW=1` for an
untimed same-hidden-state check of filtered distributions, accepted tokens,
and accepted/rejected counts. A shadow mismatch uses the native result.
Do not enable shadow during throughput measurements. Per-shape sparse/partial/dense graph counts and bypass reasons distinguish accelerated work from stock execution. A replay may still use the full
projection when the certificate fails. Direct-path logs also break down graph
rows (including padding) into interval-only, direct, Native rescue and dense
resolution. Verify the new direct and padded routes on the actual GPU;
acceptance length alone does not establish token-by-token agreement.

## Runtime settings

| Environment variable | Default | Purpose |
|---|---|---|
| `USE_LIGHTHEAD` | unset | Enable LightHead and accept the numerical assumptions |
| `LIGHTHEAD_MODE` | `performance` | Select performance or strict mode |
| `LIGHTHEAD_MAX_M` | 16 ordinary; automatic up to 128 speculative | Maximum captured logits rows (ordinary max 64; experimental TP speculative max 512) |
| `LIGHTHEAD_BATCH_SIZES` | automatic | Comma-separated exact capture shapes |
| `LIGHTHEAD_EXPERIMENTAL_BF16` | 1 in ordinary performance mode | Set 0 to disable experimental BF16; strict requires opt-in |
| `LIGHTHEAD_PRESERVE_MATMUL_PRECISION` | 0 | Preserve BF16 reduction settings and bypass incompatible heads |
| `LIGHTHEAD_SPEC_DRAFT` | unset | Enable supported TP1 greedy draft heads |
| `LIGHTHEAD_SPEC_TARGET_SAMPLING` | stochastic | TP1 target: finite stochastic sampling or legacy greedy-only |
| `LIGHTHEAD_SPEC_TARGET_TOP_K` | min(20, seed count) | Maximum supported finite top-k for stochastic target |
| `LIGHTHEAD_SPEC_TARGET_SHADOW` | 0 | Untimed native distribution and rejection-output comparison |
| `LIGHTHEAD_SPEC_TARGET_MODE` / `LIGHTHEAD_SPEC_DRAFT_MODE` | auto | TP1 greedy route: auto, direct, or native |
| `LIGHTHEAD_SPEC_DRAFT_SEED` | rowwise | Indexed draft seed projection (native, rowwise, rowwise_splitk) |
| `LIGHTHEAD_SPEC_DRAFT_SEED_COUNT` | min(8, configured seed count) | Seed count for TP1 direct mapped draft |
| `LIGHTHEAD_SPEC_PAD_M` | 1 | Enable qualified speculative padding on TP1/TP2 |
| `LIGHTHEAD_ROW_FALLBACK` | 0 | Opt in to legacy TP1 Native greedy target row rescue |
| `LIGHTHEAD_SHARE_WORKSPACE` | TP1: shared; TP2: private | Override scratch sharing with 0 or 1 |
| `LIGHTHEAD_GRAPH_MEMORY` | compact for TP1 performance; legacy otherwise | Select graph storage layout |
| `LIGHTHEAD_CACHE_DIR` | `$XDG_CACHE_HOME/lighthead` or `~/.cache/lighthead` | Local weight-statistics and Native startup cache |

Research settings, including coarse bit widths, residual stages, seed count,
TP2 query modes and the split-INT8 variants, are documented in
[TP1 experiments](research/TP1.md), [TP2 experiments](research/TP2.md) and
[split INT8](SPLIT_INT8.md). The production default is INT5 with three
one-bit residual refinements and 32 seeds.

## Startup and caching

The worker inspects the loaded floating head, imports or builds channel
statistics, creates quantized payload and residual bounds, qualifies Native
projection shapes and captures graphs. The Native cache is versioned and
rechecked against the real projection. Cache hits import opaque cuBLASLt
descriptors only with matching library versions, AlgoCheck and a fresh native
bit comparison. Native-rescore performance paths (including TP2 and greedy speculative paths) first attempt
the unchanged strict kernel-signature qualification for each capture shape.
If that shape cannot be qualified, it retries descriptor discovery without
requiring identical kernel signatures, but still requires zero logit bit
mismatches in full, gathered, eager, graph and conditional replay checks,
followed by fresh live checks. This fallback is empirical, not a proof of
all-input equality, and is not used in strict or audit modes. Strict successes retain their original descriptor selection. Experimental TP1 direct-fused rescore retains its existing qualification.
A recoverable qualification failure can disable a shape or trigger requalification. Unexpected CUDA or compilation
errors stop initialization.

Startup needs no prompt capture, training, calibration, dispatch search or
E2E-audited deployment profile. Quantized payload construction and graph
capture still occur at startup. Use a trusted local cache.

Optional experimental ordinary TP1 W5A16 coarse autotuning:
`LIGHTHEAD_COARSE_TUNE=1` measures the loaded Humming layer with CUDA Graphs
and selects per-capture-M configurations only when a repeated paired
measurement beats the default. By default it searches M>=16, up to 24
candidates per shape, using FP32 accumulation and no extra K-splits.
`LIGHTHEAD_COARSE_TUNE_MIN_M`, `LIGHTHEAD_COARSE_TUNE_MAX_CANDIDATES` and
`LIGHTHEAD_COARSE_TUNE_ITERS` control the search. No new weight format or
bound is introduced. A fresh initial-interval check precedes selection;
the ordinary graph's own startup checks still run and a rejected tuned
capture retries the default. The locally cached result is rechecked on
startup. Synthetic startup checks do not constitute all-input proof or
replace real same-state validation. This is disabled by default and does
not affect speculative, TP2, BF16 or strict/audit execution.
The `coarse tuning` log reports isolated GEMM time and packed weight/scale
bytes (payload-equivalent GB/s, not a hardware DRAM counter).

TP1 performance uses compact graph storage and shared scratch by default.
Scratch sharing relies on serialized graph replays, and the worker enforces
thread/stream admission. TP2 shared scratch is opt-in. The compact layout
reuses temporary storage across captures and checks forced fallback and
cross-shape replay during startup. More information on startup memory,
profiling, and fallback is in [development](DEVELOPMENT.md) and
[TP1 experiments](research/TP1.md).

## Numerical limits

The screening proof depends on the stated arithmetic and rounding assumptions.
A candidate set is recomputed with the original precision, and uncertain or
unsupported paths fall back. Different sampler implementations can produce
different seeded draws. For BF16 performance serving the worker disables
PyTorch reduced-precision BF16 matmul reduction to satisfy the assumptions,
which can also affect the model body. Set
`LIGHTHEAD_PRESERVE_MATMUL_PRECISION=1` to preserve the existing setting
and let incompatible heads use stock.

See [model compatibility](MODELS.md) for geometry, dtype, softcap and
speculative restrictions and the [directed bounds proof](bounds_directed_proof.md)
for details.

### Experimental initial token early exit (ordinary TP1)

The original shadow diagnostic sorts the full initial candidate packet.
`LIGHTHEAD_INITIAL_TOKEN_DIAGNOSTIC=1 LIGHTHEAD_INITIAL_TOKEN_FAST=1`
instead uses a small seed-only sort plus reductions over the initial
candidate list. A bounded vocabulary-ID bitset validates uniqueness without
sorting the survivor IDs. All initial candidate upper endpoints remain
included in the proof, including cutoff ties. An overflow or an
inconclusive proof is not a failure and proceeds to normal refinement.

`LIGHTHEAD_INITIAL_TOKEN_EARLY_EXIT=1` opts into the new execution path,
automatically selecting the fast certificate. It requires the ordinary
FP16 TP1 direct-token route, no softcap, unfused initial/refinement path,
sparse-mask validation, and finite K no larger than the seed count.
Speculative target verification needs probabilities, not just a final
sampled token, and does not use this token-only shortcut. Both fixed
parameter and dynamic parameter ordinary paths share the implementation.

For proved rows, the head omits their residual candidate work and final
direct rescoring; the existing sampler restores the independently proved
token only on a successful compact route. Invalid screening, Native
rescue failure, force, or whole-batch sampler fallback still uses the
original dense path, with no restoration of old certified tokens.
The unchanged startup Native-token check and forced-fallback check run
on the captured graph; a rejected initial certificate capture retries
without the feature. Off by default until GPU and serving validation.

Example A/B, using the same server and client settings in both runs:

```bash
# Shadow only: compare against the fully refined LightHead draw.
LIGHTHEAD_INITIAL_TOKEN_DIAGNOSTIC=1 LIGHTHEAD_INITIAL_TOKEN_FAST=1 \
LIGHTHEAD_INITIAL_TOKEN_MIN_M=16 serve_plain 1 2>&1 | tee initial_fast_shadow.log

# Actual early exit; do this as a separate server run.
LIGHTHEAD_INITIAL_TOKEN_EARLY_EXIT=1 LIGHTHEAD_INITIAL_TOKEN_MIN_M=16 \
LIGHTHEAD_ORDINARY_TIMING=1 LIGHTHEAD_ORDINARY_TIMING_EVERY=16 \
serve_plain 1 2>&1 | tee initial_fast_exit.log
```

Check `initial token certificate ready` for the actual enabled shapes.
The cumulative `proved_candidates` count is the number of initial nonseed
candidates belonging to proved rows; `skipped_candidates` is this count
only in early-exit mode. `token_mismatch` compares the probe against the
live token (independent only in shadow mode); it is not an independent
Stock audit of early-exit mode. Use the same-state verification and the
GPU unit tests for correctness, and turn off timing/diagnostics for
ordinary baseline comparisons. Early-exit mode necessarily retains its
lightweight accounting. No throughput claim is made without measurement.

The mathematical sufficient conditions are described in
[the initial certificate proof](initial_token_proof.md).

Automatic serving diagnostic snapshots use the latest completed asynchronous
copy (up to a few decode steps behind); the explicit benchmark diagnostics
RPC synchronizes and reads the exact final counters. Unqualified shapes
do not run a shadow probe merely because early exit was requested.

### Additional opt-in high-M optimizations

These switches are independent and default off. They do not relax the
certificate or change the sampling contract.

- `LIGHTHEAD_INITIAL_TOKEN_TILE=256` (also 128 or 512): with either the
  fast initial shadow or early exit enabled, partition the bounded initial
  packet into fixed tiles across the GPU. Validate the raw lower endpoint
  while packing but retain and temperature-scale only the seed lower
  endpoints; the proof needs nonseed upper endpoints, not their lower
  endpoints. A shared per-row atomic ID bitmap checks uniqueness even between
  tiles. Each active tile gives an exact contender count, maximum upper
  noised score, maximum upper logit, and upward-rounded suffix mass.
  The final row reduction uses exact integer/max reductions and upward FP64
  addition on the partial suffix masses. The same strict seed rank and mass
  proof is applied. Padding and overflow are fail-closed. A rejected tiled
  capture retries the previous single-row certificate.
- `LIGHTHEAD_DIRECTED_SEED_TILE=auto` (also 2 or 4, default 1): reuse
  each hidden vector across multiple seed dots per CTA. The original 1D
  directed multiply/reduce and stock FP32 accumulation allowance are
  preserved, as is the common kth-lower-bound and uniqueness finalizer.
  Applies wherever FP16 directed seed bounds are already selected (M>=16,
  D<=8192); BF16, smaller M, native point seeds, and current TP2 point
  seed consumers remain unchanged. In auto, choose 4 at D<=4096 and 2
  at D<=8192. Compiler/resource rejection retries the original one-seed
  CTA. Requested shape tiles and any rejection are logged.
- `LIGHTHEAD_DIRECT_SKIP_COMPACT_SAMPLER=1`: on the ordinary TP1
  direct-token route, skip the compact logits copy, temperature, sorting
  certificate and draw if **all actual rows** have a valid final-token proof.
  The GPU predicate leaves the usual route/fallback and final token
  restoration unchanged. Mixed batches retain the compact sampler. Capture
  rejection retries without the skip.

Suggested sequence (same server/client settings, vary one flag at a time,
then test the combination):

```bash
LIGHTHEAD_INITIAL_TOKEN_EARLY_EXIT=1 LIGHTHEAD_INITIAL_TOKEN_TILE=0 serve_plain 1
LIGHTHEAD_INITIAL_TOKEN_EARLY_EXIT=1 LIGHTHEAD_INITIAL_TOKEN_TILE=256 serve_plain 1
LIGHTHEAD_DIRECTED_SEED_TILE=auto serve_plain 1
LIGHTHEAD_DIRECT_SKIP_COMPACT_SAMPLER=1 serve_plain 1

# Combined experiment
LIGHTHEAD_INITIAL_TOKEN_EARLY_EXIT=1 LIGHTHEAD_INITIAL_TOKEN_TILE=256 \
LIGHTHEAD_DIRECTED_SEED_TILE=auto LIGHTHEAD_DIRECT_SKIP_COMPACT_SAMPLER=1 \
serve_plain 1 2>&1 | tee ordinary_next_opt.log
```

Use the startup logs to confirm the actual enabled early-exit tile sizes
and compact skip shapes. `exact_native_no_rescue_steps` in serving
diagnostics indicates batches with no Native candidate rescue on the
direct-token head (a useful estimate of all-direct opportunities, not a
measurement of latency saved by the sampler skip). Run without timing
instrumentation for the final throughput comparison.

Correctness tests (on a GPU with the benchmark's vLLM install):

```bash
python -m unittest -v \
  lighthead.native.lt_backend.test_cuda_initial_tiled \
  lighthead.native.lt_backend.test_cuda_seed_tile \
  lighthead.native.lt_backend.test_cuda_direct_sampler_skip
```

### High-M refinement experiments

The original Coarse/Norm auxiliary-stream overlap experiment has been removed
after showing no measurable improvement. Coarse autotuning remains independent
and opt-in; grouped seed tiling and compact sampler skipping remain off by
default. Compare the new experiments against tiled initial early exit alone,
not against a run with unrelated changes enabled.

- `LIGHTHEAD_REFINE_BALANCE=1`: replace the default two/three-plane
  progressive refinement CTA grid at M>=16 with a GPU prefix-planned
  queue of row-local candidate chunks. Each CTA owns an initial job and
  atomically claims additional jobs. No host reads, no change to residual
  arithmetic or cutoff decisions. Default pool 512 CTAs and chunk 4; for
  small workloads the planner uses single-candidate chunks. Advanced knobs
  `LIGHTHEAD_REFINE_BALANCE_CTAS` and `LIGHTHEAD_REFINE_BALANCE_CHUNK`.
  Snapshots/stage-count profiles, split INT8 and small M remain on the
  existing grid. Ordinary TP1 capture rejection retries the original grid.
- `LIGHTHEAD_INITIAL_TOKEN_MID_EXIT=1` with tiled initial early exit:
  after plane one, try an additional bounded full-list token proof on
  unresolved rows (default cap 512 including seeds,
  `LIGHTHEAD_MID_TOKEN_CAP` override at most 512). A certified row skips
  subsequent residual planes and final direct rescore. Inconclusive,
  oversized and unsafe rows continue the original refinement. No
  speculative target probability shortcut. The split introduces an
  additional kernel boundary, so a higher proof rate is not automatically
  faster. If capture rejects the extra proof, retry the initial proof alone.

Both switches are independent and default off. With both enabled, the
remaining two-plane refinement uses the balanced queue. Benchmark each
standalone and only then together (same client, no timing instrumentation):

```bash
# Reference: initial tiled proof only
LIGHTHEAD_INITIAL_TOKEN_EARLY_EXIT=1 LIGHTHEAD_INITIAL_TOKEN_TILE=256 serve_plain 1
# A: queue only
LIGHTHEAD_INITIAL_TOKEN_EARLY_EXIT=1 LIGHTHEAD_INITIAL_TOKEN_TILE=256 LIGHTHEAD_REFINE_BALANCE=1 serve_plain 1
# B: stage-one proof only
LIGHTHEAD_INITIAL_TOKEN_EARLY_EXIT=1 LIGHTHEAD_INITIAL_TOKEN_TILE=256 LIGHTHEAD_INITIAL_TOKEN_MID_EXIT=1 serve_plain 1
# A+B
LIGHTHEAD_INITIAL_TOKEN_EARLY_EXIT=1 LIGHTHEAD_INITIAL_TOKEN_TILE=256 LIGHTHEAD_REFINE_BALANCE=1 LIGHTHEAD_INITIAL_TOKEN_MID_EXIT=1 serve_plain 1
```

Inspect `balanced refinement M=` and `first refinement token proof ready M=`
at startup, and `first refinement token certificate` for actual proof and
skipped-candidate counts. Ordinary timing's refinement span includes the
new queue planner or the split and middle proof; do not compare only
the cost of the residual kernel. The independent same-state harness
supports `--verify-highm balance|mid|both` (see DEVELOPMENT.md) and records
observed qualification, last-replay queue work and the newly proved rows.
These experiments need GPU performance and same-state validation before
enabling by default.
