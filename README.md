# LightHead

LightHead is a training-free, calibration-free vLLM plugin for LM head
acceleration that improved end-to-end throughput.

## Performance and correctness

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


### Medium-size MoE evaluation (experimental)

The reviewed model contract includes Qwen3-30B-A3B (Qwen3 MoE) and
Qwen3.5-35B-A3B (both canonical and NVIDIA vLLM 0.34.0 Qwen3.5 classes).
Use a local body-quantized checkpoint with a floating, unquantized LM Head.
The Gemma4-26B-A4B path is experimental **TP1, FP16, fixed-request
progressive benchmark / same-state audit only**. Its tied head requires
identical embedding storage. The adapter widens the raw FP16 threshold
to preserve rounded softcap ties, then applies stock softcap before
sampling. TP2, dynamic serving, speculative decoding and split-INT8
Gemma softcap are not enabled. GPU validation is still required.

```bash
python scripts/benchmark_speed.py --model /models/moe-checkpoint --out runs/moe_tp1 \
  --tp 1 --dtype half --assume-rn --batch-sizes 1 2 4 8 16 32 64 \
  --max-m 64 --max-model-len 1024 --waves 2 --stock-repeats 1 --speed-repeats 1
```

For Qwen MoE TP2, use the same command with `--tp 2` and a different
output directory. Add `--tp2-query-fallback --tp2-query-mode direct_fused_global`
to test the fixed-request global-threshold experiment. Compare the
same-state audit separately before relying on it.

`fallback_summary.csv` reports per-C coverage and dense head utilization;
each speed run additionally writes `fallback.json` and
`fallback_by_shape.csv`. The historical compact-fast metric excludes
TP1 native-sampler rescue, although that route avoids a dense head.
`dense_head_pct_of_attempted` counts only rows that use a full head
(including query-local dense rescue). Unattempted output tokens are
reported separately. M=0 scheduler bypass counts are steps, not tokens.
TP1 full-head fallback is separated into head rejection, split tie and
sampler rejection; TP2 legacy reports the global route rather than
inventing per-query causes. TP2 rank-local candidate counters are not summed
as independent output-token counts. A fallback-only run with actual
attempts is reported explicitly rather than claimed as acceleration.

Default `LIGHTHEAD_MODE=performance` pads ordinary TP1 decode rows to the
smallest qualified capture M that fits, without adding more default Graphs
(1..16,32,64 for max M=64). For tighter VRAM, use
`--head-shapes 1 2 4 8 16 32 64`. `LIGHTHEAD_MODE=strict` disables padding
and uses the prior exact-shape contract (TP>=2/speculative serving use stock).
Use `--lighthead-mode strict` for the benchmark, or `--audit-head` for detailed
same-state verification. Padding can change FP16 rounding vs. an unpadded stock
projection. `fallback_by_shape.csv` separates actual rows, captured M and extra
padding rows; coverage never counts dummy tokens. See [serving guide](docs/PLUGIN.md)
for capture-memory tradeoffs.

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

FP16 acceleration supports TP=1 and TP=2. For experimental BF16 at TP=1,
larger batch shapes, and model compatibility, see the [serving guide](docs/PLUGIN.md).

### Speculative decoding with EAGLE-3

This example enables LightHead on the target and draft heads at TP=1.
Use greedy requests (`temperature: 0`) for target acceleration.
The example sets vLLM's context limit to 2048 tokens. Adjust `--max-model-len`
for your workload.

```bash
CUDA_VISIBLE_DEVICES=0 USE_LIGHTHEAD=1 \
LIGHTHEAD_SPEC_DRAFT=1 vllm serve JunHowie/Qwen3-8B-GPTQ-Int4 --dtype half --tensor-parallel-size 1 \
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
