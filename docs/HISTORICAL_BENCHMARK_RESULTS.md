# Historical LightHead results

These are the earlier README benchmark results, not the final Qwen matrix.

### HTTP serving benchmarks (NVIDIA L40S)

Stochastic target sampling (temperature 0.6, top-k 20, top-p 0.95);
only the EAGLE3 draft is greedy. Values are output tokens/s,
**Stock vLLM with native Triton top-k/top-p → LightHead**. These are
server-mode measurements using Spec-Bench, not offline generation results.

| Model | TP | Decoding | C1 | C8 | C16 | C32 |
|---|---:|---|---:|---:|---:|---:|
| Qwen3.5-9B GPTQ INT4 | 1 | Plain | 89.94 → **104.30** (+15.97%) | 584.24 → **654.72** (+12.06%) | 964.12 → **1067.23** (+10.69%) | 1449.24 → **1566.67** (+8.10%) |
| Qwen3.5-9B GPTQ INT4 | 1 | EAGLE3 | 156.13 → **178.88** (+14.57%) | 904.40 → **975.31** (+7.84%) | 1341.53 → **1390.69** (+3.66%) | 1626.12 → **1644.28** (+1.12%) |
| Qwen3.5-9B GPTQ INT4 | 2 | Plain | 152.80 → **168.17** (+10.06%) | 915.27 → **994.50** (+8.66%) | 1419.58 → **1531.12** (+7.86%) | 1972.29 → **2111.09** (+7.04%) |
| Qwen3.5-9B GPTQ INT4 | 2 | EAGLE3 | 226.90 → **243.09** (+7.14%) | 1248.40 → **1355.47** (+8.58%) | 1744.27 → **1907.96** (+9.38%) | 2083.25 → **2341.54** (+12.40%) |
| Qwen3.6-35B-A3B AWQ | 1 | Plain | 130.26 → **146.63** (+12.57%) | 568.22 → **599.71** (+5.54%) | 791.63 → **824.41** (+4.14%) | 1111.96 → **1134.46** (+2.02%) |
| Qwen3.6-35B-A3B AWQ | 2 | Plain | 184.19 → **187.71** (+1.91%) | 812.31 → **834.76** (+2.76%) | 1126.38 → **1150.08** (+2.10%) | 1550.11 → **1583.08** (+2.13%) |
| Gemma4-26B-A4B AWQ | 1 | Plain BF16 | 147.99 → **168.01** (+13.53%) | 619.54 → **657.20** (+6.08%) | 926.63 → **968.45** (+4.51%) | 1365.65 → **1389.83** (+1.77%) |
| Gemma4-26B-A4B AWQ | 2 | Plain BF16 | 201.63 → **207.64** (+2.98%) | 875.46 → **895.71** (+2.31%) | 1286.19 → **1323.96** (+2.94%) | 1831.63 → **1901.42** (+3.81%) |

Qwen3.5-9B's four configurations passed same-state Native checks:
124,743 target rows/tokens and 63,256 draft rows, with zero observed
mismatches. Gemma4-26B BF16 TP2 passed 24,155 checked rows with zero mismatches
and 99.72% device-only replay. These are empirical checks under matching
hidden states and sampling metadata, not a universal floating-point proof.

These are initial one-repeat server results with a reused Stock baseline.
The two MoE TP1 rows are from the earlier server matrix. The Qwen3.6 TP2
retest is a throughput measurement; its new same-state audit is pending. See [serving results, coverage, versions and commands](SERVING_RESULTS.md).
The default-enablement change itself is awaiting GPU regression testing.

<details>
<summary>Historical offline benchmark results</summary>

On NVIDIA DGX Spark (GB10), LightHead improves end-to-end throughput by **16.33–26.79%** over vLLM with Qrita and **21.57–28.08%** over vLLM without Qrita, with 100% token agreement against the Qrita-disabled reference in all evaluated runs.

### NVIDIA DGX Spark (GB10)

| Concurrency | vLLM w/o Qrita (tok/s) | vLLM w/ Qrita (tok/s) | LightHead (tok/s) | Gain vs. Qrita | Gain w/o Qrita | E2E token agreement |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 39.09 | 39.48 | 50.06 | +26.79% | +28.08% | 100% |
| 2 | 60.05 | 60.70 | 74.61 | +22.92% | +24.25% | 100% |
| 4 | 99.70 | 101.45 | 122.24 | +20.49% | +22.61% | 100% |
| 8 | 176.90 | 181.48 | 215.91 | +18.97% | +22.05% | 100% |
| 16 | 316.54 | 330.78 | 384.81 | +16.33% | +21.57% | 100% |

<details>
<summary>NVIDIA L40S benchmark results</summary>

On NVIDIA L40S, LightHead improves end-to-end throughput by **12.46–13.86%** over vLLM with Qrita and **14.20–17.39%** over vLLM without Qrita.

| Concurrency | vLLM w/o Qrita (tok/s) | vLLM w/ Qrita (tok/s) | LightHead (tok/s) | Gain vs. Qrita | Gain w/o Qrita | E2E token agreement |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 123.69 | 124.31 | 141.25 | +13.62% | +14.20% | 100% |
| 2 | 181.41 | 184.86 | 210.49 | +13.86% | +16.03% | 100% |
| 4 | 296.27 | 304.48 | 345.83 | +13.58% | +16.73% | 100% |
| 8 | 518.93 | 539.09 | 609.10 | +12.99% | +17.37% | 100% |
| 16 | 932.07 | 972.93 | 1094.17 | +12.46% | +17.39% | 100% |

</details>

Both benchmarks use Qwen3-8B-GPTQ-Int4, vLLM 0.34.0, and TP=1.
Throughput values are means of three timed runs per configuration.
All 744 generated sequences (372 per GPU) matched the Qrita-disabled
vLLM reference token-for-token. See the [benchmark setup and verification commands](DEVELOPMENT.md#reported-tp1-results).

### Additional multi-model L40S results (TP=1 and TP=2)

With stochastic sampling (temperature 0.6, top-k 20, top-p 0.95), at
concurrency 64 and TP=2, Gemma4 E4B INT4 and Qwen3.5-9B INT4 improved
throughput by **41.40%** and **30.87%**, respectively, versus vLLM without
Qrita, with 100% observed E2E token agreement. Both models also matched at
TP=1 and the other tested concurrency levels (1, 16, 32).

Independent Stock runs can themselves diverge, including at TP=1.
In the initial 36 configurations, all checked same-state tokens matched, although
two configurations had incomplete verification coverage.

**Known limitation: Gemma4-26B-A4B AWQ INT4 (G32).**

| TP | Check | C1 | C16 | C32 | C64 |
|---:|---|:---:|:---:|:---:|:---:|
| 1 | E2E | − | − | − | − |
| 1 | Same-state | ○ | ○ | ○ | ○ |
| 2 | E2E | − | − | − | − |
| 2 | Same-state | ○ | ○ | ○ | **×** |

○ = exact token agreement, × = same-state mismatch, − = repeated Stock vLLM runs already diverged with LightHead disabled.
At TP=2 and C=64, same-state verification detected **2 mismatches out of 8,192 tokens**.
Gemma 4's logit softcap can produce rounded ties. Differences in floating-point accumulation order during FP16/BF16 logit computation can also change values near sampling boundaries. These are potential sources of token mismatches; the specific cause of the two observed mismatches has not yet been established.

See the
[full multi-model benchmark results and reproduction commands](BENCHMARKS.md)
for per-configuration results, baseline repeatability, fast-path coverage,
and incomplete or unaccelerated cases. Use
[same-state accuracy checks](research/TP2.md#accuracy-and-reproducibility)
to distinguish head agreement from independent E2E reproducibility.

Set `VLLM_ENABLE_V1_MULTIPROCESSING=0` before running
`benchmark_speed.py` for reproducible comparisons. For throughput-only
measurements with multiprocessing, explicitly pass `--allow-multiprocessing`.

</details>

