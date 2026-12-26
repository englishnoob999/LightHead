# Earlier L40S same-state audits and route diagnostics

Measurements reported on 2026-12-25. The current throughput matrix and
measurement method are in [BENCHMARKS.md](BENCHMARKS.md). The checks below
were collected on earlier revisions and are not a new audit of that matrix.

## Setup and provenance

- NVIDIA L40S, one or two GPUs for TP1/TP2.
- vLLM development build `0.1.dev26393+gf247de72b` (Qwen4 container);
  Spec-Bench, 128 prompts, output length cap 256, C=1/8/16/32,
  request rate unlimited, 8 warmups, seed 1270000.
- Stochastic target: temperature 0.6, top-k 20, top-p 0.95.
  Speculative decoding uses EAGLE3 with 3 proposed tokens and greedy draft,
  standard rejection sampling. Native Triton top-k/top-p dispatch was
  witnessed on the Stock baseline; not attributed to Qrita without
  an independent implementation witness.
- Ordinary: FULL_AND_PIECEWISE CUDA graphs, async scheduling on; Spec:
  PIECEWISE and the engine's speculative scheduling default.
  Both arms use identical vLLM settings. INT4 is model-weight quantization,
  not LightHead's progressive screening bit width.
- The natural route coverage was sampled from earlier one-repeat runs
  with Stock reused from `runs/server_night`. These are diagnostic statistics.
- Qwen3.5: `InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128`, FP16, progressive INT5,
  `BLR2/Eagle3-Qwen3.5-9B` draft. Source: `runs/refactor_after`, revision
  `2856403`, same-state audit `runs/final_audit` at `d3b2750`.
- Qwen3.6: `QuantTrio/Qwen3.6-35B-A3B-AWQ`, FP16, progressive INT5.
  TP1 source `runs/server_night`; TP2 source `runs/qwen36_35b_tp2_new`
  (reported throughput; exact run revision not independently confirmed).
- Gemma4: `axteam/gemma-4-26B-A4B-it-AWQ-4bit`, BF16, progressive INT7.
  TP1 source `runs/server_night`; TP2 source `runs/gemma26_bf16_bench`
  and `runs/gemma26_bf16_shadow`, revision `f103a0b`.

## Same-state Native audit

| Model | TP | Decoding | Target checked rows/tokens | Draft checked rows | Observed mismatches |
|---|---:|---|---:|---:|---:|
| Qwen3.5-9B | 1 | Plain | 24,576 | — | 0 |
| Qwen3.5-9B | 1 | EAGLE3 | 33,853 | 31,827 | 0 |
| Qwen3.5-9B | 2 | Plain | 25,355 | — | 0 |
| Qwen3.5-9B | 2 | EAGLE3 | 40,959 | 31,429 | 0 |
| Gemma4-26B | 2 | Plain BF16 | 24,155 | — | 0 |

For the Qwen3.5 ordinary TP1 check, the offline dynamic sampler was used
with HTTP route coverage measured separately. The Spec shadows validate
filtered logits, acceptance/rejection counts and sampled tokens; the draft
checks compare greedy proposals. The Gemma check confirms both-rank
agreement, all actual M=1..32 qualified, 74 deliberately forced fallback
steps and 24,064 of 24,131 rows on the device-only path. Extra allocated
memory was 1,112,653,824 bytes (about 1.04 GiB) per GPU.

These are same-state tests, not independent E2E repeatability or
unconditional exactness proofs. Native descriptor and point-rescore
compatibility are tested empirically. The historical Gemma4-26B-A4B AWQ INT4 G32 TP2/C64 same-state check had
2 mismatches out of 8,192 tokens. A separate query-shadow retest found
17 of 520,192 retained logits differing from Native (maximum absolute
error 0.0625) despite no audited candidate omissions. These older correctness
findings are not resolved by the C<=32 measurements.

## Natural route coverage (different sampling scopes)

| Case | Scope | Compact / observed rows | Native rescue / fallback | Device replay |
|---|---|---:|---|---:|
| Qwen3.5 TP1 plain | Same-state offline | 24,432 / 24,576 (99.41%) | — | — |
| Qwen3.5 TP1 plain | Sampled HTTP batch-route rows | 24,916 / 25,166 (99.01%) | 250 Stock-route rows | — |
| Qwen3.5 TP1 Spec target | Sampled capture rows | 145,441 / 145,768 (99.78%) | 327 rescue; 0 full fallback | — |
| Qwen3.5 TP2 plain | Sampled natural device rows | 0 / 1,589 | 1,589 sparse rescue; 0 Stock (100% fast) | 99.73% |
| Qwen3.5 TP2 Spec target | Sampled device graph rows | 157,330 / 157,853 (99.67%) | 523 sampler rescue; 0 full head | 99.83% |

Draft coverage is reported separately as graph/shape evidence, not as a
row percentage. Do not combine denominators. Forced shadow fallback is
not natural coverage; missing evidence is not zero.

## Historical TP2 regression and recovery

CPU-side decision synchronization caused regressions when the Stock engine
could use asynchronous scheduling. Device-only recovery improves this path.
The corresponding newer same-state audits and reported throughput should
be considered separately; see [BENCHMARKS.md](BENCHMARKS.md).

## Reproduce

```bash
python scripts/benchmark_refactor.py --out runs/refactor_after --reuse-stock-root runs/server_night
python scripts/verify_final.py --timed-root runs/refactor_after --out runs/final_audit
```

See [runtime options](PLUGIN.md) for production defaults and explicit
benchmark/ablation flags. The new default-enablement change does not
constitute a new measured throughput result; repeat GPU verification before
merging development to the stable main branch.

## MoE decode bottleneck diagnostic

Run `python scripts/profile_decode_stages.py --out runs/moe_decode_stages`
to profile both Qwen3.6-35B and Gemma4-26B at TP2, Stock and LightHead,
using the same HTTP server settings as above. No shadow or host-decision
profiling is enabled. The diagnostic records CUDA events every eight pure
decode steps and polls them without synchronization. It reports the matched
slower TP rank's per-step GPU stream spans: total, model/other, Stock
LM-head projection, full sample path, and inter-call gap. A phase's summary
uses actual M=C, while the CSV retains all observed actual M. It also
reports the stock and remaining LightHead Amdahl bounds from eliminating
the *entire* sample path; these are conditional step-level bounds, not E2E
throughput predictions. Check the GPU device replay evidence and number of
samples. The diagnostic's altered execution cannot be used as a timed result.
