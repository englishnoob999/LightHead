# LightHead benchmarks

## Results: NVIDIA L40S

Output token throughput (tokens/s): Stock → **LightHead** (relative gain).
C is the number of concurrent requests; TP is the tensor parallel size.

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

LightHead improves **76 of 80** measured conditions, with a geometric mean
gain of **5.65%** (plain: +7.03%; speculative: +4.28%).
The highest gain is +20.11% on Qwen3.5-4B TP1 at C1.
Small gains and losses may be measurement noise; each condition was measured once.

Measurements were collected on December 26, 2026. The original matrix
(`runs/qwen_final`, preset introduced in `c50de65`) used 128 requests at every
concurrency. Three speculative configurations were updated after improvements:

- Qwen4 TP2 MTP: `94b0a96`, 128 requests at every C.
- Qwen3.8-27B TP2 MTP: `runs/qwen38_27b_mtp_tp2_fix`.
- Qwen3.5-4B TP1 EAGLE3: `1efcc27`, `runs/qwen35_4b_native_draft`.

The last two reruns used 16 requests at C1 in both arms and reused the
original Stock results at C8/16/32. These C1 results should not be used
to rank configurations measured with 128 requests. The remaining 17
rows are unchanged. The later automatic draft selection policy may
change the route for other TP1 EAGLE3 configurations; those measurements
have not yet been repeated with that policy.

## Results: NVIDIA DGX Spark (GB10)

Single GPU (TP1), measured December 26, 2026, LightHead commit `f56227b`.
Output tokens/s: Stock → **LightHead** (relative gain).

| Model | TP | Decoding | C1 | C8 | C16 | C32 |
|---|---:|---|---:|---:|---:|---:|
| lazybrick/Qwen3.5-4B-Kiln-GPTQ-W4A16-g128 | 1 | Plain | 57.31 → **84.43** (+47.3%) | 371.74 → **446.08** (+20.0%) | 565.53 → **656.24** (+16.0%) | 742.73 → **827.20** (+11.4%) |
| lazybrick/Qwen3.5-4B-Kiln-GPTQ-W4A16-g128 | 1 | EAGLE3 (3 tokens) | 93.85 → **109.37** (+16.5%) | 460.53 → **499.52** (+8.5%) | 608.63 → **643.60** (+5.8%) | 626.83 → **665.89** (+6.2%) |
| InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 | 1 | Plain | 22.76 → **28.31** (+24.4%) | 177.99 → **204.67** (+15.0%) | 293.21 → **332.43** (+13.4%) | 416.19 → **459.04** (+10.3%) |
| InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 | 1 | EAGLE3 (3 tokens) | 46.93 → **57.22** (+21.9%) | 257.14 → **283.44** (+10.2%) | 379.42 → **394.72** (+4.0%) | 450.56 → **455.16** (+1.0%) |

All 16 reported conditions improve, with a geometric mean gain of
**14.1%** (calculated from the displayed throughput values) and a peak of **+47.3%** (Qwen3.5-4B plain, C1).

The reported workload uses Spec-Bench, output length 256, temperature 0.6,
top-k 20, top-p 0.95, seed 1270000 and max model length 8192.
The EAGLE3 drafts are the same 4B/9B checkpoints listed below, with three
greedy draft tokens. The benchmark script defaults to 16 requests at C1
and 128 at C8/16/32; the exact request counts, memory budget and vLLM build
were not included with the reported GB10 results. These are separate GB10 throughput measurements;
the L40S aggregate does not include them.

## Measurement method (L40S)

- Hardware: NVIDIA L40S, 48 GB per GPU (one or two GPUs).
- Software: vLLM `0.1.dev26393+gf247de72b`, Model Runner V2.
- Stock and LightHead use the same model, sampling settings, dtype,
  KV-cache budget and server/client configuration.
- Stock uses vLLM's native Triton top-k/top-p sampler. FlashInfer sampling
  is disabled in both arms.
- Startup, CUDA Graph capture, warmups and correctness checks are not
  included in the timed results. Failed or incomplete requests invalidate
  the measurement.
- EAGLE3 accelerates both target and draft; MTP accelerates the target
  with the original greedy draft.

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

### Model settings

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

## Reproduce

From the repository root, in a compatible vLLM/CUDA container.
The converted Qwen3.6 EAGLE3 draft must already be available.

```bash
python -m pip install -e . --no-deps
python scripts/prepare_bench.py

python scripts/benchmark_matrix.py \
  --final-qwen --skip-mtp-shadow --repeats 1 --num-prompts-c1 128 \
  --out runs/qwen_final
```

This runs all 20 Stock/LightHead pairs at C=1, 8, 16 and 32.
The current default is 16 requests at C1 and 128 otherwise;
`--num-prompts-c1 128` reproduces the original workload.
For a new run using that faster default, omit the flag and use a new output directory.

If a run is interrupted, rerun the same command to resume. Completed
compatible results are reused. Use a new output directory when changing
the model, workload or memory settings. Per-run manifests record the
exact settings, software revisions and commands.

```bash
cat runs/qwen_final/matrix_summary.md
```

### Single-GPU or non-L40S hardware

GPU names are detected automatically. On a single GPU (including DGX Spark),
select TP1:

```bash
python scripts/benchmark_matrix.py \
  --final-qwen --tp1-only --devices 0 --skip-mtp-shadow \
  --repeats 1 --out runs/qwen_single_gpu
```

Use `--matrix-case qwen35_4b_plain_tp1 qwen35_9b_plain_tp1` to run only
the two small plain models. Adjust memory budgets with
`--gpu-memory-utilization` and `--kv-cache-gib` if necessary.
The table above is specific to L40S; other GPUs and speculative
checkpoints require their own validation.

## Correctness checks (separate from throughput)

The same-state checks compare the original vLLM head and LightHead using
identical hidden states and sampling inputs. The following results are
from separate audits on December 25–26, not a correctness audit of every
throughput result in the table above.

| Model | TP | Decoding | Target checked rows/tokens | Draft checked rows | Observed mismatches |
|---|---:|---|---:|---:|---:|
| Qwen3.5-9B | 1 | Plain | 24,576 | — | 0 |
| Qwen3.5-9B | 1 | EAGLE3 | 33,853 | 31,827 | 0 |
| Qwen3.5-9B | 2 | Plain | 25,355 | — | 0 |
| Qwen3.5-9B | 2 | EAGLE3 | 40,959 | 31,429 | 0 |
| Qwen3.5-4B | 1 | EAGLE3 | 37,888 | 29,310 | 0 |
| Gemma4-26B | 2 | Plain BF16 | 24,155 | — | 0 |

The Qwen3.5-9B TP1 plain check used an offline sampler; the 4B EAGLE3
audit used the later Native compact draft implementation.
The final MTP matrix is throughput-only; its same-state audit was skipped.
An earlier Qwen3.8-27B TP1 MTP audit observed a numerical mismatch.
An older Gemma4-26B TP2/C64 audit also observed 2 mismatched tokens out of
8,192. These results are not evidence of universal bitwise equivalence.
See the [technical report](TECHNICAL_REPORT.md) for the mathematical guarantee.

## Verify default serving parity

The optimizations are selected automatically when `USE_LIGHTHEAD=1`
is set. To check that ordinary serving selects the same settings as
the benchmark (with the same vLLM parameters):

```bash
python scripts/verify_serving_defaults.py --out runs/verify_serving_defaults
```

Qwen3.5-4B TP1 EAGLE3, Qwen3.8-27B TP2 MTP and Qwen4 TP2 MTP
all passed this check on L40S on December 26. This verifies the selected
settings and actual accelerated execution, not throughput or universal
numerical equivalence.
