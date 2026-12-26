# LightHead

LightHead is a training-free, calibration-free vLLM plugin that accelerates
the LM head to improve end-to-end throughput.

## Performance and correctness

### Where LightHead helps most

LightHead is most effective when the LM head accounts for a substantial
fraction of decode latency: small and mid-sized models, particularly
at low to moderate concurrency. The following are selected serving
results on NVIDIA L40S, compared with Stock vLLM's native Triton
top-k/top-p sampler (output token throughput).

| Model | TP | Decoding | C1 | C8 | C16 | C32 |
|---|---:|---|---:|---:|---:|---:|
| Qwen3.5-4B GPTQ INT4 | 1 | Plain | **+20.11%** | +12.54% | +9.06% | +8.10% |
| Qwen3.5-4B GPTQ INT4 | 2 | Plain | +12.24% | +9.14% | +10.17% | +9.88% |
| Qwen3.5-9B GPTQ INT4 | 1 | Plain | +15.95% | +12.47% | +9.14% | +6.83% |
| Qwen3.5-9B GPTQ INT4 | 2 | EAGLE3 | +5.70% | +8.28% | +10.32% | **+10.64%** |

Across the full five-model Qwen matrix (TP1/TP2, plain/speculative,
C=1/8/16/32), LightHead improved **74 of 80** measured conditions,
with a geometric mean speedup of **5.12%**. Gains are smaller for
larger models and not universal: Qwen4 TP2 MTP regressed at low
concurrency. These are single-repeat measurements, not confidence
intervals. The target uses stochastic sampling (temperature 0.6,
top-k 20, top-p 0.95); drafts are greedy.

See the [full results, settings and reproduction command](docs/FINAL_QWEN_RESULTS.md)
for all conditions, including regressions and limited acceleration coverage.
The final matrix uses explicit experimental flags, not all enabled by
a bare `USE_LIGHTHEAD=1`.

### Correctness

In earlier same-state audits on Qwen3.5-9B, all 124,743 checked target
rows/tokens and 63,256 draft rows matched the Native reference.
Gemma4-26B BF16 TP2 also passed 24,155 checked rows. These tests are
empirical, not a universal floating-point proof, and do not establish
bitwise agreement for every configuration in the new throughput matrix.
See [audit results and coverage](docs/SERVING_RESULTS.md) and
[historical benchmarks and known limitations](docs/HISTORICAL_BENCHMARK_RESULTS.md).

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
