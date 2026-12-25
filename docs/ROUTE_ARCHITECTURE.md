# Four serving routes: shared engine and adapters

Baseline for this audit: commit 80a7cd1 (TP2 Native compact greedy draft).
This is an implementation inventory, not a claim that every optional route
qualifies or is used for every model. Shape qualification, dtype, softcap,
request parameters and installed vLLM ABI are still authoritative.

## Feature inventory

| Stage | TP1 ordinary | TP2 ordinary | TP1 Spec target | TP2 Spec target |
|---|---|---|---|---|
| Head metadata, progressive coarse/norm/bounds/refine | Shared `build_shard_head` and `candidates_dynamic` | Same on each vocabulary shard | Same | Same on each shard |
| Seed and initial cutoff | Dynamic K, Native or directed interval seed | Native seed by default; rank-local or global lower cutoff | Fixed bounded K; qualified direct uses Native seed | Native, split columns at larger shapes; global lower cutoff on qualified high-Q routes |
| Rowwise screening | Batch failure plus active-row token proof in direct path | Rowwise | Rowwise on Q>1 when qualified | Rowwise on optimized Q>=16; otherwise legacy union |
| Short-list rescore | Direct stochastic token certificate (FP16, qualified M>=16 by default) | Local fused short list / tiled long list, qualified FP16/BF16 score packets | Qualified or experimental exact direct *logit* packet for Q>=16 | Qualified or interval-checked local top-k packet on Q>=16 |
| Candidate union | Sparse-list union when enabled, otherwise dense mask; M1 special retained | Direct query route avoids union; legacy local union remains | Sparse-list union opt-in, otherwise dense; grouped retry | Same sparse/dense union and grouped retry on optimized path |
| Failed-row head rescue | Small qualified candidate-column Native union at original M | Local bucketed dense rescue; replicated full head device fallback opt-in for compatible FP16 | Small qualified dense row shape, original-M full restore | Multiple qualified local dense buckets, then actual-M projection |
| Final sampler | Certified direct token and compact sampler; stock fallback | Global wire packet and sampler/repair | Compact rejection verifier and native rejection fallback | Same compact verifier semantics, TP wire; device-only replicated recovery opt-in |
| Runtime model adapter | `integration/vllm/live.py` | `integration/tensor_parallel/live.py` | `integration/vllm/live.py` | `integration/tensor_parallel/live.py` |

The draft is a separate greedy consumer, not a stochastic target. TP1 uses its
mapped greedy interval/Native path where qualified; TP2 defaults to Native
compact mapped winner exchange. The TP2 optional certified draft is an
ablation, not the recommended default.

Differences worth keeping: TP2 cannot emit a final local stochastic token
before the global top-k support is known. Spec verification must retain the
probabilities and RNG semantics required by native rejection sampling.
BF16/softcap and Native GEMM shape qualifications cannot be waived merely
because another route has a matching interface.

## Phase 1: shared capture-time Native candidate processing

* `bounds/screening/union_dispatch.py` owns the sparse-list vs dense-mask
  compaction launch for ordinary TP1, TP1 Spec, TP2 local/legacy and TP2 Spec.
  TP2 ordinary direct query-local rescore intentionally does not enter a union.
  The original dense tile widths (including legacy fixed 64) and row-label
  / padding semantics are explicit, not silently standardized.
* `native/lt_backend/union_rescue.py` owns the existing capacity planner and
  the flat primary + two grouped retry child branches for TP1 rowwise
  greedy/stochastic and TP2 stochastic Spec. The caller supplies its original
  Native projection, packet emission, independently qualified shapes and
  accounting. TP1 direct token single-union rescue remains separate because
  its predicate and certificate output are different.
* `integration/tensor_parallel/global_threshold.py` owns both the rank-local
  forced-screen row gate and the shared cutoff, not the ordinary adapter.
* Existing `NativeRescoreHead.candidates_dynamic`, compact verifier,
  shape dispatch, and exact mathematical checks remain the foundation.

These Python helpers run during construction/warmup, not in the timed graph
replay. No new GPU launch, data movement, host readback, altered branch order,
new qualification criterion or changed default is intended. The kernel bodies
and Native descriptors remain unchanged. GPU regression validation is still
required before replacing more code. Source fingerprint changes intentionally
invalidate stale qualification evidence.

## Phase 2: shared seed stage and graph construction

* `native/lt_backend/seed_stage.py` is the common seed-ID selection,
  buffer allocation, Native/directed/rowwise projection and cutoff
  finalization for fixed and dynamic head captures. Existing static and
  dynamic Triton launch specializations, split-column Native shape,
  per-row failure semantics, softcap widening, rank cutoff collective,
  timing event order, and temporary buffer lifetimes are retained.
  Mode selection remains capture-time policy; no backend is newly enabled.
* `integration/graph_runtime/lifecycle.py` now supplies the shared
  side-stream warmup/barriers, eager branch-body execution and conditional
  graph capture used by BatchPath, TP2 collective, speculative projection,
  compact verifier, draft and device fallback. All ranks retain the
  existing collective admission order, warmup repetition counts, graph
  ownership and pool choices. No replay-time Python is introduced.
* `integration/shape_policy.py` already owns capture shapes and the
  smallest-qualified-bucket mapping, and the shared vLLM speculative
  staging code already owns verified row duplication. Keep per-route
  qualification probes separate instead of trading correctness for a
  single universal shape check.

Phase 2 regression tests (in addition to Phase 1):

```bash
python -m unittest -v \
  lighthead.integration.graph_runtime.test_cpu_lifecycle \
  lighthead.native.lt_backend.test_cpu_seed_policy \
  lighthead.native.lt_backend.test_cuda_seed_bounds \
  lighthead.integration.tensor_parallel.test_cuda_draft \
  lighthead.integration.tensor_parallel.test_cuda_device_fallback \
  lighthead.integration.tensor_parallel.test_cuda_spec_device
```

## Follow-up phases (after GPU regression verification)

1. Consolidate remaining graph staging, active-row bookkeeping and native
   row-rescue planning where the same predicate and exact shape contract
   hold. Never force a union into TP2 ordinary direct, or introduce
   conditional collectives.
2. Normalize route diagnostics into comparable seen/attempt/direct/native/
   stock row metrics while preserving existing log names for benchmarks.
3. With the four adapters validated, address the remaining FP16/BF16 device
   fallback disparity and TP1 Spec high-M screening as separate optimizations.

## Phase 1 regression gate

Run from the same GPU benchmark container used for the baseline:

```bash
python -m unittest -v \
  lighthead.bounds.screening.test_cpu_union_dispatch \
  lighthead.bounds.screening.test_cuda_sparse_union \
  lighthead.native.lt_backend.test_cuda_grouped_native_dispatch \
  lighthead.native.lt_backend.test_cuda_spec_sampling \
  lighthead.native.lt_backend.test_cuda_stochastic_token
```

Then independently compare same-state correctness and HTTP throughput in all
four routes, with matching settings on the baseline and refactor. In particular,
check actual active shapes, target and draft replay, direct/Native/Stock row
coverage, and zero mismatched tokens/steps:

- TP1 ordinary: existing `scripts/verify_same_state.py` (C=16,32, then variable
  M and parameters); serving test separately.
- TP1 Spec: `benchmark_serving.py --spec-shadow --spec-sparse-union`.
- TP2 ordinary: `benchmark_serving.py --tp2-serving-shadow --tp2-device-fallback`.
- TP2 Spec: `benchmark_serving.py --spec-shadow --spec-sparse-union
  --tp2-spec-device-fallback --tp2-spec-global-cutoff` (Native compact draft
  default). Expect actual target and draft replay.
- Timed runs omit shadow and use identical flags on both code versions,
  C=1,8,16,32 and the existing stochastic target parameters.
  Reuse a matching Stock measurement; compare LightHead against LightHead
  before claiming regression or improvement. Multiple repeats and a baseline
  recheck are preferred if the delta is near measurement noise.

Do not use the old overnight matrix as the refactor control: its TP2 device
fallback settings and draft mode differ from the most recent accelerated runs.

## Phase 3: separate route coverage and four-route HTTP regression

`scripts/benchmark_refactor.py` runs the four Qwen3.5-9B FP16 serving
variants, with the measured TP2 device-only recovery, global Spec cutoff
and Native compact draft explicitly selected. No audit options are
enabled during timed runs. Each subprocess uses the same existing serving
benchmark and owns its own server; the active repository is not switched.

Measure the current checkout, reusing compatible Stock measurements:

```bash
python scripts/benchmark_refactor.py --out runs/refactor_after \
  --reuse-stock-root runs/server_night
cat runs/refactor_after/regression_summary.md
```

For a controlled before/after comparison, create a separate baseline
worktree at 80a7cd1 and run it using the new controller. This can reuse the
same Stock measurements in both runs; it does not reinstall the plugin or
alter the active working tree. The child server gets the selected checkout
on PYTHONPATH.

```bash
git worktree add --detach /tmp/lighthead-before-refactor 80a7cd1
python scripts/benchmark_refactor.py --checkout /tmp/lighthead-before-refactor \
  --out runs/refactor_before --reuse-stock-root runs/server_night
python scripts/benchmark_refactor.py --out runs/refactor_after_pair \
  --reuse-stock-root runs/server_night --compare runs/refactor_before
cat runs/refactor_after_pair/regression_summary.md
```

Use separate output directories on retries. The comparison refuses to
calculate a relative LightHead gain for mismatched manifests (including
model, dataset, server arguments, sampling parameters, acceleration flags
and environment). Use three repeats if measuring small differences.

Natural coverage for the ordinary routes and same-state shadows for Spec
are untimed independent runs (do not reuse Stock):

```bash
python scripts/benchmark_refactor.py --audit-only --out runs/refactor_audit \
  --concurrency 32 --num-prompts 32 --output-len 128
cat runs/refactor_audit/coverage_summary.md
```

The JSON report preserves measurement scope: sampled GPU graph rows,
host route rows, device-only replay coverage, or shape-only evidence.
Unavailable counters are null, not zero. TP2 ordinary device-only
natural coverage uses a bounded asynchronous snapshot of its existing
decision buffer every 16 steps, only in the explicit coverage audit;
it does not change the captured route or issue timed diagnostic copies.
The Spec shadow deliberately exercises forced recovery, so its fallback
rate must not be interpreted as timed natural fallback frequency.
TP1 ordinary coverage is sampled batch-route row equivalents (mixed
rescue batches are kept separate). Existing TP1 same-state and TP2
ordinary shadow checks remain useful as independent correctness gates.

### Final four-route same-state audit

After a completed timed run, run the following in the same checkout/container:

```bash
python scripts/verify_final.py --timed-root runs/refactor_after --out runs/final_audit
cat runs/final_audit/final_audit.md
```

No Stock throughput measurement is repeated. The two ordinary routes collect
natural HTTP coverage before their separate shadow audits. The TP1 ordinary
shadow uses the offline dynamic sampler with fixed M=16/32; TP2 ordinary uses
the actual live device-fallback route. Both speculative target shadows
compare filtered support/values and rejection tokens to the original Native
reference; both draft shadows check the actual greedy proposals. TP1 draft
shadow is diagnostic-only. Forced fallback in a shadow is not natural coverage:
the report reuses the matching prior timed Spec counters instead (including the
source revision). The JSON retains the sampled scopes and raw route counts;
a missing ratio is not zero. A PASS describes observed same-state agreement,
not a proof that all possible floating-point inputs agree. All timing and
sampling parameters of the production paths are unchanged.

Use `--case qwen35_9b_spec_tp2` for an individual route and a new output
directory for retries, or increase `--num-prompts`, `--output-len` and
`--plain-waves` for a longer audit. `--dry-run` lists all commands.

### Development: ordinary TP2 BF16 device-only fallback

The ordinary TP2 device-only route accepts BF16,
including the existing reviewed Gemma softcap adapter. No new speculative
BF16 route is admitted. Both ranks must qualify the actual-M replica against
the stock model-state logits before the GPU-only fallback is usable. Softcap
is applied to the native BF16/FP16 logits before FP32 sampling, with the same
three rounded operations. The fallback has one shared native-dtype scratch
of `max_actual_M * vocab * 2` bytes when softcap is active, plus one replicated
native head shard per rank. The BF16 scheduler rejects temperatures outside
the existing BF16 contract before the ranks enter the device-only route.
A failed allocation or bitwise/logit/token qualification leaves the host
route available. There is no change to existing BF16 candidate interval
assumptions; universal agreement with opaque GEMM kernels is not implied.
FP16-only stochastic token repair remains disabled for BF16/softcap.

Run the TP2 device-fallback CUDA test first, then run the untimed
`--tp2-serving-shadow --tp2-device-fallback` audit on the actual BF16 model.
The shadow must pass and report device replay plus forced fallback before
using the new route in throughput results.


### Public default parity

Public performance mode resolves the proven device recovery, speculative
greedy draft, sparse Native union and native Triton sampler settings by
default. An explicit environment override always wins. Ordinary M defaults
to at most 32 and respects model/scheduler geometry; the existing higher
explicit limits still work. BF16 Gemma4 selects progressive INT7 unless
overridden. No request sampling, speculative method, scheduler, or graph
mode is silently rewritten. Device recovery requires shared compatibility
and memory admission on both ranks, then the existing actual-M
qualification. The new defaults must be validated with actual GPU replay.
The benchmark CLI supports `--no-tp2-device-fallback` and
`--no-tp2-spec-device-fallback` for historical host-only ablations.
