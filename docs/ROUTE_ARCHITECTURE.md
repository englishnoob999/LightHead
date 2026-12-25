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
