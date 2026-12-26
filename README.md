# LightHead

LightHead is a training-free, calibration-free vLLM plugin for LM head
acceleration that improved end-to-end throughput.

## Performance and correctness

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
retest is a throughput measurement; its new same-state audit is pending. See [serving results, coverage, versions and commands](docs/SERVING_RESULTS.md).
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
vLLM reference token-for-token. See the [benchmark setup and verification commands](docs/DEVELOPMENT.md#reported-tp1-results).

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
[full multi-model benchmark results and reproduction commands](docs/BENCHMARKS.md)
for per-configuration results, baseline repeatability, fast-path coverage,
and incomplete or unaccelerated cases. Use
[same-state accuracy checks](docs/research/TP2.md#accuracy-and-reproducibility)
to distinguish head agreement from independent E2E reproducibility.

Set `VLLM_ENABLE_V1_MULTIPROCESSING=0` before running
`benchmark_speed.py` for reproducible comparisons. For throughput-only
measurements with multiprocessing, explicitly pass `--allow-multiprocessing`.

</details>

## How it works

1. Use Humming Native INT5 for a fast approximate projection over the full vocabulary.
2. Use error bounds and up to three 1-bit residual refinement stages to eliminate
   tokens that cannot affect sampling.
3. Recompute the remaining logits from the original 16-bit weights. If the
   candidate or sampler check fails, run the full native-precision head.

The full-vocabulary pass uses low-bit arithmetic, and the 16-bit pass usually
projects only a small set of candidates. See the [technical report](docs/TECHNICAL_REPORT.md)
for the algorithm and [error bounds](docs/bounds_directed_proof.md).

## Quick start

Install into a matching CUDA environment with vLLM 0.34.0, PyTorch with
conditional CUDA graphs, Triton, FlashInfer, and Humming Native.

```bash
python3 -m pip install --no-deps -e .

USE_LIGHTHEAD=1 \
  vllm serve JunHowie/Qwen3-8B-GPTQ-Int4 --dtype half --max-num-seqs 16
```

FP16 and qualified ordinary BF16 acceleration support TP=1 and TP=2.
In performance mode, ordinary serving captures up to 32 logits rows by default
(bounded by the engine's configured maximum). Qualified TP2 device recovery
and greedy draft acceleration are attempted automatically with
`USE_LIGHTHEAD=1`. Memory/layout/qualification failures retain the existing
host or Stock paths. Explicit vLLM settings are respected; see the
[serving guide](docs/PLUGIN.md) for opt-outs and compatibility.

### Speculative decoding with EAGLE-3

This example enables LightHead on the target and draft heads at TP=1.
Use stochastic target requests (e.g., temperature 0.6, top-k 20, top-p 0.95); only the draft is greedy.
The example sets vLLM's context limit to 2048 tokens. Adjust `--max-model-len`
for your workload.

```bash
CUDA_VISIBLE_DEVICES=0 USE_LIGHTHEAD=1 \
vllm serve JunHowie/Qwen3-8B-GPTQ-Int4 --dtype half --tensor-parallel-size 1 \
  --max-model-len 2048 --max-num-seqs 1 \
  --compilation-config '{"cudagraph_mode":"PIECEWISE"}' \
  --speculative-config '{"method":"eagle3","model":"RedHatAI/Qwen3-8B-speculator.eagle3","num_speculative_tokens":3,"draft_sample_method":"greedy","rejection_sample_method":"standard"}'
```

## Experimental split INT8 (branch only)

Opt in to a single low-bit refinement instead of the default three sign planes:

```bash
USE_LIGHTHEAD=1 LIGHTHEAD_SPLIT_INT8_HIGH_BITS=5 \
  vllm serve JunHowie/Qwen3-8B-GPTQ-Int4 --dtype half --tensor-parallel-size 1 --max-num-seqs 16
```

High bits can be 3–7; the remainder of the 8-bit code is refined in one
packed CUDA kernel. This is an unmeasured TP1 FP16 experiment, not the
backend used for the results above. See [experiment details](docs/SPLIT_INT8.md).

## Demo

Run the terminal demo to see stock vLLM and LightHead generate from the same
prompt and compare their token IDs.

```bash
CUDA_VISIBLE_DEVICES=0 python3 scripts/demo_match.py \
  --model JunHowie/Qwen3-8B-GPTQ-Int4 --assume-rn --tp 1 --out runs/demo_tp1
```

```bash
--- Prompt 1 ---
Explain in English how GPU memory bandwidth affects large language model inference speed, with concrete numerical examples. /no_think
--- Stock ---
GPU memory bandwidth is a critical factor that determines how fast data can be transferred between the GPU's memory ...
--- LightHead ---
GPU memory bandwidth is a critical factor that determines how fast data can be transferred between the GPU's memory ...

============================================================
RESULT: EXACT MATCH (PASS)
Generated text : 1/1 responses identical (100.00%)
Token IDs      : 512/512 positions identical (100.00%)
LightHead acceleration: ACTIVE (511 accelerated tokens; separate from match count)
============================================================
Generation time (reference only; normal vLLM + streaming; excludes load/warmup):
  Stock     : 12.95 s | 39.53 tok/s
  LightHead : 10.38 s | 49.30 tok/s
  Relative throughput: 1.247x
```

See the [developer guide](docs/DEVELOPMENT.md) for Docker setup, benchmark
commands, and diagnostics.

### Resumable five-model Qwen serving matrix (L40S)

Run the final preset from the installed checkout:

```bash
python scripts/benchmark_matrix.py --final-qwen --skip-mtp-shadow --repeats 1 --out runs/qwen_final
```

This schedules 20 Stock/LightHead pairs (40 timed arms): Qwen3.5-4B GPTQ,
Qwen3.5-9B GPTQ, Qwen3.6-35B-A3B AWQ, Qwen3.8-27B INT4 and Qwen4-35B-A3B
AWQ, each TP1/TP2 and Plain/Spec; concurrency 1/8/16/32, 128 prompts,
256 output tokens, temperature 0.6, top-k 20, top-p 0.95.
EAGLE3 uses three draft tokens for 4B/9B/35B-A3B; native MTP uses two
for Qwen3.8 and Qwen4. The 35B EAGLE3 checkpoint is the previously converted
`drafts/qwen36_eagle3_vllm` (override via `--qwen36-draft`).
The new 4B EAGLE3 candidate `yuyijiong/Qwen3.5-4B-Eagle3` has not yet been
qualified in vLLM; if needed, provide a compatible draft with
`--qwen35-4b-draft` when starting a fresh matrix.

The preset keeps INT5/FP16 for the Qwen3.x models, INT7/BF16 for Qwen4,
ordinary FP16 TP1 radix cutoff, ordinary TP2 exact Triton dense Top-k
and device-only replay, and Qwen4 TP2 Stock BF16 reduction permission
plus explicit Lt for ordinary fallback. Spec uses the established device-only
TP2 route and Native compact EAGLE3 draft; experimental speculative Top-k,
tile-max, and fused restore remain off. Cross-model applicability of the
new ordinary Top-k/cutoff options is being measured here, not assumed.

Re-run exactly the same command (and output directory) after an interruption
or code fix. Completed Stock arms and complete qualified pairs are reused;
failed pairs receive new numbered attempts, and remaining cases continue.
The manifest pins workload and preset flags, not the Git revision:
`matrix_summary.csv` records each completed comparison's revision.
Stock compatibility is checked again before reuse. A changed workload,
checkpoint or preset requires a fresh output directory so unlike measurements
are not mixed. Failed and interrupted attempts retain logs.
Use `--dry-run` to see commands without loading models.
The Markdown and CSV summaries are refreshed after each case.
The command above intentionally skips the separate MTP same-state audit;
these are throughput results, not new correctness proofs. A missing
qualification or target replay is not accepted as a successful pair.
