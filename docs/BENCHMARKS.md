# LightHead benchmarks

## Results: NVIDIA L40S

Latest server-mode measurements, reported 2026-12-26 from
`runs/qwen_final/matrix_summary.md` (final matrix preset introduced in
commit `c50de65`), with the three subsequent reruns described below. Stock → **LightHead** output tokens/s (relative gain).
All five checkpoints are listed by their actual model identifier.

| Model | TP | Decoding | C1 | C8 | C16 | C32 |
|---|---:|---|---:|---:|---:|---:|
| lazybrick/Qwen3.5-4B-Kiln-GPTQ-W4A16-g128 | 1 | Plain | 183.57 → **220.49** (+20.11%) | 1060.67 → **1193.67** (+12.54%) | 1619.68 → **1766.42** (+9.06%) | 2213.36 → **2392.73** (+8.10%) |
| lazybrick/Qwen3.5-4B-Kiln-GPTQ-W4A16-g128 | 1 | EAGLE3 (3 tokens) | 245.15 → **262.10** (+6.91%) | 1424.84 → **1509.96** (+5.97%) | 1929.94 → **1998.66** (+3.56%) | 1955.14 → **2018.29** (+3.23%) |
| lazybrick/Qwen3.5-4B-Kiln-GPTQ-W4A16-g128 | 2 | Plain | 248.45 → **278.87** (+12.24%) | 1342.66 → **1465.44** (+9.14%) | 1928.46 → **2124.59** (+10.17%) | 2610.26 → **2868.05** (+9.88%) |
| lazybrick/Qwen3.5-4B-Kiln-GPTQ-W4A16-g128 | 2 | EAGLE3 (3 tokens) | 233.04 → **245.82** (+5.48%) | 1355.26 → **1415.80** (+4.47%) | 2173.58 → **2267.78** (+4.33%) | 2536.90 → **2837.13** (+11.83%) |
| InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 | 1 | Plain | 89.98 → **104.33** (+15.95%) | 583.40 → **656.15** (+12.47%) | 978.63 → **1068.04** (+9.14%) | 1463.66 → **1563.68** (+6.83%) |
| InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 | 1 | EAGLE3 (3 tokens) | 155.99 → **178.82** (+14.64%) | 902.22 → **978.29** (+8.43%) | 1335.43 → **1383.19** (+3.58%) | 1656.09 → **1647.12** (-0.54%) |
| InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 | 2 | Plain | 152.94 → **172.35** (+12.69%) | 918.43 → **1009.73** (+9.94%) | 1417.25 → **1541.26** (+8.75%) | 1995.82 → **2121.41** (+6.29%) |
| InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 | 2 | EAGLE3 (3 tokens) | 223.65 → **236.40** (+5.70%) | 1240.71 → **1343.47** (+8.28%) | 1731.27 → **1909.92** (+10.32%) | 2088.67 → **2310.93** (+10.64%) |
| QuantTrio/Qwen3.6-35B-A3B-AWQ | 1 | Plain | 132.85 → **146.81** (+10.51%) | 568.52 → **600.84** (+5.68%) | 795.59 → **827.24** (+3.98%) | 1098.69 → **1147.07** (+4.40%) |
| QuantTrio/Qwen3.6-35B-A3B-AWQ | 1 | EAGLE3 (3 tokens) | 228.17 → **247.22** (+8.35%) | 844.57 → **856.17** (+1.37%) | 1174.29 → **1209.37** (+2.99%) | 1465.88 → **1486.64** (+1.42%) |
| QuantTrio/Qwen3.6-35B-A3B-AWQ | 2 | Plain | 183.58 → **195.68** (+6.59%) | 813.61 → **848.20** (+4.25%) | 1114.99 → **1164.38** (+4.43%) | 1534.62 → **1574.83** (+2.62%) |
| QuantTrio/Qwen3.6-35B-A3B-AWQ | 2 | EAGLE3 (3 tokens) | 220.28 → **223.22** (+1.33%) | 1148.12 → **1187.40** (+3.42%) | 1624.03 → **1675.39** (+3.16%) | 1957.37 → **2088.61** (+6.70%) |
| RedHatAI/Qwen3.8-27B-INT4 | 1 | Plain | 47.71 → **52.55** (+10.14%) | 289.89 → **311.91** (+7.60%) | 452.24 → **476.03** (+5.26%) | 612.53 → **638.21** (+4.19%) |
| RedHatAI/Qwen3.8-27B-INT4 | 1 | MTP (2 tokens, Native draft) | 75.35 → **79.69** (+5.76%) | 414.47 → **427.59** (+3.17%) | 585.30 → **596.24** (+1.87%) | 581.22 → **596.83** (+2.69%) |
| RedHatAI/Qwen3.8-27B-INT4 | 2 | Plain | 79.99 → **86.38** (+7.99%) | 437.20 → **459.12** (+5.01%) | 670.74 → **701.92** (+4.65%) | 904.32 → **938.95** (+3.83%) |
| RedHatAI/Qwen3.8-27B-INT4 | 2 | MTP (2 tokens, Native draft) | 116.00 → **117.24** (+1.07%) | 593.03 → **608.88** (+2.67%) | 818.92 → **838.14** (+2.35%) | 816.44 → **848.26** (+3.90%) |
| Brian6145/Qwen4-35B-A3B-AWQ-INT4 | 1 | Plain | 116.04 → **124.22** (+7.05%) | 491.51 → **506.36** (+3.02%) | 697.27 → **703.19** (+0.85%) | 929.99 → **925.04** (-0.53%) |
| Brian6145/Qwen4-35B-A3B-AWQ-INT4 | 1 | MTP (2 tokens, Native draft) | 164.91 → **170.57** (+3.43%) | 701.08 → **709.76** (+1.24%) | 866.58 → **853.30** (-1.53%) | 869.43 → **860.48** (-1.03%) |
| Brian6145/Qwen4-35B-A3B-AWQ-INT4 | 2 | Plain | 147.27 → **151.48** (+2.86%) | 637.75 → **651.18** (+2.11%) | 885.58 → **921.67** (+4.08%) | 1148.50 → **1155.99** (+0.65%) |
| Brian6145/Qwen4-35B-A3B-AWQ-INT4 | 2 | MTP (2 tokens, Native draft) | 158.77 → **166.59** (+4.93%) | 874.54 → **888.11** (+1.55%) | 1276.93 → **1311.84** (+2.73%) | 1467.58 → **1515.15** (+3.24%) |

Across 80 measurements, LightHead improved **76/80**, with a geometric
mean throughput gain of **5.65%**. Plain: 39/40, +7.03%; speculative:
37/40, +4.28%. Across the 18 model/concurrency groups with matching request counts,
LightHead was fastest in all 18. The two shorter C1 reruns are not used
for cross-configuration rankings.

The strongest gains are in small and mid-sized models, especially
ordinary Qwen3.5-4B/9B. Qwen4 TP2 MTP was remeasured on
commit `94b0a96` after correcting invalid device-route qualification.
It reuses the original Stock measurements and now improves all four C.
That rerun is throughput-only. Qwen3.8-27B TP2 MTP was remeasured after
FP16 device-route qualification recovery (`runs/qwen38_27b_mtp_tp2_fix`).
Qwen3.5-4B TP1 EAGLE3 was remeasured after the Native compact mapped draft
change (`1efcc27`, `runs/qwen35_4b_native_draft`), with a separate passing
same-state audit. These two reruns use 16 requests for C1 in both arms;
C8/C16/C32 remain 128 requests and reuse the original Stock baselines.
The other 17 rows remain from the original matrix.
All results use one timed repetition per condition, so small gains and
losses may be measurement noise.

All reported EAGLE3 configurations now observed target and draft replay;
Qwen3.5-4B TP1 uses the Native GEMM plus compact mapped argmax path for its
padded draft vocabulary. Native MTP uses an unchanged greedy draft;
its separate same-state audits were skipped for this throughput-only matrix.
Startup qualification and replay evidence are not correctness proofs.
See [same-state audits and route coverage](#earlier-same-state-audits).

## Measurement method

### Hardware and software

- NVIDIA L40S, 48 GB per GPU; TP1 uses one GPU and TP2 uses two.
- vLLM development build reported for gpu-04: `0.1.dev26393+gf247de72b`,
  using Model Runner V2. The original per-case Git revisions, versions,
  checkpoint metadata, device topology and environment are in the run manifests.
- Both arms use the same checkpoint, dtype, device(s), explicit KV-cache
  budget, model server arguments, client requests and sampler settings.
  No offline timing or PyTorch sampler substitution is used for these results.
- Stock runs with `USE_LIGHTHEAD=0`; LightHead with `USE_LIGHTHEAD=1`
  and the model-specific preset below. Both disable FlashInfer sampling
  (`VLLM_USE_FLASHINFER_SAMPLER=0`). A separate untimed Stock witness
  established native Triton top-k/top-p dispatch for every reported C.
  The witness is not part of the timed servers.

### Workload

| Setting | Value |
|---|---|
| Dataset | Spec-Bench, pinned dataset prepared by `scripts/prepare_bench.py` |
| Client | `vllm bench serve`, OpenAI-compatible chat completions |
| Requests / warmups | 128 / 8 per timed C, except 16 C1 requests for the 4B TP1 EAGLE3 and 27B TP2 MTP reruns |
| Output length | 256 tokens maximum |
| Concurrency | 1, 8, 16, 32 |
| Request rate | unlimited |
| Target sampling | temperature 0.6, top-k 20, top-p 0.95 |
| Seed | 1270000 |
| Thinking | disabled |
| Max model length / max batched tokens | 8192 / 32768 |
| Prefix caching | disabled |
| Linear backend | auto |
| Plain decoding | FULL_AND_PIECEWISE CUDA graphs; async scheduling on |
| Speculative decoding | PIECEWISE CUDA graphs; engine scheduling default |
| Draft / rejection | greedy draft, standard stochastic target rejection |
| Metric | successfully generated output tokens per second |

Both serving benchmark scripts now default to 16 timed requests at C1
and 128 at the other concurrency levels. The original matrix used 128 at every C; pass `--num-prompts-c1 128`
to reproduce the original workload or resume an existing 128-request
matrix. The two shorter C1 reruns use the new 16-request default. With `--reuse-stock`, C1 is remeasured if its
request count differs; unchanged Stock results are reused. Use a new
matrix output directory when the workload changes.

Each pair has independent Stock and LightHead server lifetimes. Both arms
receive identical client and serving settings; startup, graph capture,
untimed witness, qualification and audits are excluded from measurement.
The harness rejects failed or incomplete client request batches.

### Model-specific preset

| Model | dtype | LH base bits | KV GiB/GPU (TP1 / TP2) | GPU utilization (TP1 / TP2) | Spec |
|---|---|---:|---:|---:|---|
| Qwen3.5-4B | FP16 | 5 | 4 / 4 | 0.9 / 0.9 | EAGLE3, 3 tokens |
| Qwen3.5-9B | FP16 | 5 | 8 / 8 | 0.9 / 0.9 | EAGLE3, 3 tokens |
| Qwen3.6-35B-A3B | FP16 | 5 | 8 / 4 | 0.9 / 0.6 | EAGLE3, 3 tokens |
| Qwen3.8-27B | FP16 | 5 | 8 / 4 | 0.9 / 0.6 | MTP, 2 tokens |
| Qwen4-35B-A3B | BF16 | 7 | 4 / 4 | 0.9 / 0.9 | MTP, 2 tokens |

EAGLE3 draft checkpoints:
`yuyijiong/Qwen3.5-4B-Eagle3`, `BLR2/Eagle3-Qwen3.5-9B`,
and the converted local `drafts/qwen36_eagle3_vllm` respectively.
Qwen4 MTP uses index sharing. Native MTP adaptive verification is disabled.

The preset enables ordinary FP16 TP1 radix cutoff, ordinary TP2 exact
Triton dense Top-k and GPU-only fallback, and Qwen4 TP2 BF16 Stock precision
permission (plus explicit cuBLASLt dense rescue for ordinary decode).
Spec uses the existing TP2 device-only replay path and compact greedy EAGLE3
draft. Unmeasured speculative Top-k, tile-max and fused restore experiments
are off; sparse speculative union is on. The results measure this combined
preset, not the individual contribution of each optimization. The measured
Qwen preset is now also selected automatically in normal `USE_LIGHTHEAD=1`
serving. Explicit benchmark flags retain their original on/off semantics
for ablation. Actual startup qualification can still reject an optional
route safely. Qwen4 MTP's device path is enabled by default for compatibility
with this preset; supported shapes still require Native qualification.

## Reproduce

From the repository root, in a compatible vLLM/CUDA container.
The local converted Qwen3.6 EAGLE3 draft must already be available.
Keep the exact same checkpoint revision and software environment in both arms.

```bash
python -m pip install -e . --no-deps
python scripts/prepare_bench.py

python scripts/benchmark_matrix.py \
  --final-qwen --skip-mtp-shadow --repeats 1 --num-prompts-c1 128 \
  --out runs/qwen_final
```

The controller runs all 20 pairs (40 timed server configurations);
every pair is measured at all four concurrency levels.
For a publication-quality repetition use `--repeats 3` with a fresh output
directory, and report median plus min/max. Do not combine timing
numbers from different sampler, cache, scheduler, graph or hardware settings.

To inspect the exact generated commands without loading models:

```bash
python scripts/benchmark_matrix.py \
  --final-qwen --skip-mtp-shadow --repeats 1 --num-prompts-c1 128 \
  --out runs/qwen_final --dry-run
```

Use `--devices 0,1` to select GPUs, `--qwen36-draft` for a different local
converted draft, and `--qwen35-4b-draft` or `--qwen4-model` for explicitly
different checkpoints (use a fresh matrix directory if settings change).
### Single-GPU or non-L40S hardware

The same harness supports a single GPU, including DGX Spark (GB10).
GPU model names are detected automatically with `nvidia-smi` for the
selected devices and pinned in the matrix and child manifests.
An explicit `--platform` overrides the detected label; if unavailable,
the harness reports Unknown rather than assuming L40S. A TP2 selection with only one supplied GPU is rejected at
argument validation. For an initial GB10 run, select the cached 4B and
9B models:

```bash
python3 scripts/prepare_bench.py
python3 scripts/benchmark_matrix.py \
  --final-qwen --tp1-only --devices 0 \
  --matrix-case qwen35_4b_plain_tp1 qwen35_9b_plain_tp1 \
  --repeats 1 --out runs/qwen_gb10_plain
```

Omit `--matrix-case` to select all 10 TP1 pairs. The original per-case
memory presets are unchanged on every platform. Optional
`--gpu-memory-utilization 0.75` and `--kv-cache-gib 8` override them in
both arms; use a new output directory for changed budgets. These example
budgets are not a measured GB10 optimum. Avoid comparing across budgets
or machines as if they were the same experiment.

Before timing an unverified GB10 speculative configuration, use:

```bash
python3 scripts/verify_serving_defaults.py \
  --tp1-only --devices 0 \
  --matrix-case qwen35_4b_spec_tp1 qwen35_9b_spec_tp1 \
  --out runs/verify_serving_defaults_gb10
```

This checks qualification, presets and observed replay, not universal
numerical equivalence or throughput. Draft support depends on the
installed vLLM and actual checkpoint.

If resuming an older matrix without a platform field, the controller
uses its recorded command labels (legacy default L40S). A conflicting
label or changed workload requires a new directory rather than
silently relabeling existing results. Check port 8000 is free, or select
another `--port`. The client timeout can be increased with
`--client-timeout` if a slow GPU needs it.

The default output files are:

- `matrix_summary.md` and `matrix_summary.csv`: all completed pairs.
- `matrix_manifest.json`: pinned workload, preset and attempts.
- `<case>/attempt-NNN*/manifest.json`: per-run settings and provenance.
- `speed.csv`, `summary.csv`: repetitions, throughput and latency.
- `qrita_evidence.json`, `route_coverage.json`, server and client logs:
  sampler evidence, observed route coverage where available and diagnostics.

After an interruption or code fix, rerun the same command with the same
output directory. Qualified completed pairs are skipped; completed Stock
arms are reused after compatibility checks; unsuccessful attempts retain
numbered logs and are retried. Preserve per-case revisions when comparisons
span a code fix. Use a fresh output directory for a changed workload,
checkpoint or preset. The matrix continues after a failed case and returns
nonzero if cases are incomplete. Do not treat missing replay or qualification
as a successful acceleration result.

```bash
cat runs/qwen_final/matrix_summary.md
```

## Correctness checks (separate from throughput)

The command above intentionally skips the separate MTP same-state audit.
Remove `--skip-mtp-shadow` to require it before MTP timing; use a fresh
output directory for independent audit-gated measurements. For ordinary TP2 and speculative same-state audits, run a separate untimed
comparison with `--tp2-serving-shadow` or `--spec-shadow`.
Compare the same hidden states, actual sampling parameters, native reference
and random state. Independent Stock runs can themselves diverge; identical
hidden-state tests isolate head and sampler differences. Neither a sampled
PASS nor startup qualification is a universal floating-point equivalence proof.
Historical unsupported or mismatched cases remain documented separately.


The following evidence was collected on 2026-12-25 on earlier revisions
(Qwen3.5 audit `runs/final_audit`, Gemma BF16 `runs/gemma26_bf16_shadow`).
It is not a new audit of the full final throughput preset. The later 4B
Native compact draft audit is listed separately below.

### Earlier same-state audits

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

### Latest mapped draft same-state audit (2026-12-26)

Qwen3.5-4B TP1 EAGLE3, `1efcc27`,
`runs/qwen35_4b_native_draft_shadow`: PASS. The stochastic target checked
2,560 steps and 37,888 rows with zero mismatched steps. The greedy mapped
draft checked 29,310 rows with zero mismatched steps; target and draft
replay were both observed, with all draft shapes M=1..32 qualified.
This is a separate same-state diagnostic, not an E2E exactness proof.

### Natural route coverage (different sampling scopes)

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


## Verify default serving parity

The final matrix uses explicit flags to make measurements reproducible.
To check the public plugin's automatic selection against those flags:

```bash
python -m unittest -v lighthead.research.test_cpu_serving_defaults
python scripts/verify_serving_defaults.py --out runs/verify_serving_defaults
```

The CPU tests compare the actual options and environment for all 20 cases,
including explicit opt-outs and out-of-scope models. The GPU verifier starts
two LightHead HTTP servers per case (explicit benchmark preset, then default
selection with no LightHead optimization overrides). It makes short real
requests at C=1/8/16/32, compares the per-rank effective configurations and
qualified shapes, and requires the expected live replay. It fails on missing
qualification or replay evidence rather than counting Stock-only inference
as a match. All EAGLE3 cases now require both target and draft replay;
the verifier compares qualified Native compact draft mode and observed
replay, plus the common FP16/BF16 MTP verifier recovery modes on TP2.
These paths are selected automatically by `USE_LIGHTHEAD=1`, without
extra LightHead flags. For TP1 mapped EAGLE3 drafts, the startup policy
now prefers the Native compact route when the ideal weight-read saving
`((16 - base_bits) / 8) * vocab * hidden / peak_memory_bandwidth` is below
300 microseconds. Peak bandwidth is derived from CUDA device attributes;
this is a static heuristic, not an autotune or a measured latency.
The selected route still must qualify. Unsupported aligned-screening
layouts use Native compact; if the bandwidth is unknown, the previous
eligibility-first ordering is retained. The threshold was added after
the measurements above; aligned draft cases may need remeasurement. The verifier keeps the two arms' vLLM settings identical;
it does not claim equivalence across different user-selected schedulers,
CUDA graph modes, KV budgets or speculative configurations.
No Stock timing is performed and the short probes are not throughput data.
Results and logs are saved in `preset_results.json` and per-case directories.
Use `--matrix-case qwen35_4b_spec_tp1 qwen38_27b_mtp_tp2 qwen4_35b_mtp_tp2`
with the verifier for a smaller smoke test; by default all 20 cases run.
A same-state correctness audit is a separate test from this deployment parity
check. The GPU verifier should be run in the matching CUDA/vLLM environment.

On L40S, the selected route-parity cases `qwen35_4b_spec_tp1`,
`qwen38_27b_mtp_tp2`, and `qwen4_35b_mtp_tp2` all reported PASS on
2026-12-26 (`runs/verify_final_routes`). The two MTP cases passed after
`f56227b` resolved the worker's draft default from the actual speculative
method. This establishes the observed parity for those three cases,
not a new 20-case GPU verification or throughput measurement.
