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
C=1/8/16/32), LightHead improved **76 of 80** measured conditions,
with a geometric mean speedup of **5.65%**. Gains are smaller for
larger models and not universal. Three speculative rows were remeasured after route fixes, with two using
16 requests at C1 in both arms. These are single-repeat measurements,
not confidence intervals. The target uses stochastic sampling (temperature 0.6,
top-k 20, top-p 0.95); drafts are greedy.

On DGX Spark (GB10), LightHead improves all 16 reported Qwen3.5-4B/9B
plain and EAGLE3 conditions, reaching **+47.3%** on 4B plain at C1.
See the [DGX Spark results](docs/BENCHMARKS.md#results-nvidia-dgx-spark-gb10).

See the [full results, settings and reproduction command](docs/BENCHMARKS.md)
for all conditions, including regressions and limited acceleration coverage.
For a single GPU (including DGX Spark), see the [portable benchmark commands](docs/BENCHMARKS.md#single-gpu-or-non-l40s-hardware).
The measured Qwen optimization preset is now selected automatically by
`USE_LIGHTHEAD=1`; see the [deployment parity verification](docs/BENCHMARKS.md#verify-default-serving-parity).

### Correctness

In earlier same-state audits on Qwen3.5-9B, all 124,743 checked target
rows/tokens and 63,256 draft rows matched the Native reference.
The subsequent Qwen3.5-4B TP1 EAGLE3 Native compact draft audit also passed
37,888 target rows and 29,310 draft rows with zero mismatched steps.
Gemma4-26B BF16 TP2 also passed 24,155 checked rows. These tests are
empirical, not a universal floating-point proof, and do not establish
bitwise agreement for every configuration in the new throughput matrix.
See [correctness checks and known limitations](docs/BENCHMARKS.md#correctness-checks-separate-from-throughput).

## How it works

1. Use Humming Native INT5 with norm-scale-aware weighted L3 quantization for a fast approximate projection over the full vocabulary.
2. Use error bounds and up to three 1-bit residual refinement stages to eliminate
   tokens that cannot affect sampling.
3. Recompute the remaining logits from the original 16-bit weights. If the
   candidate or sampler check fails, run the full native-precision head.

The full-vocabulary pass uses low-bit arithmetic, and the 16-bit pass usually
projects only a small set of candidates. See the [technical report](docs/TECHNICAL_REPORT.md)
for the algorithm and mathematical proof.

## Quick start

Install in a CUDA environment with a compatible vLLM **Model Runner V2**,
PyTorch with conditional CUDA graphs, Triton, FlashInfer and Humming Native.

```bash
python -m pip install --no-deps -e .

USE_LIGHTHEAD=1 vllm serve InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 \
  --dtype half --max-num-seqs 32
```

LightHead is opt-in: plain `vllm serve` without `USE_LIGHTHEAD=1` uses
Stock. FP16 and qualified BF16 heads support TP1 and TP2. Requests or
shapes that cannot be safely accelerated retain the original vLLM path.
The plugin uses additional GPU memory for head assets and recovery graphs.
The default performance mode selects the final measured optimization preset
for the supported Qwen families and checks compatibility at startup.
Explicit overrides remain possible. Other model families keep their existing
qualified routes.
The plugin does not change user-selected scheduler, CUDA Graph mode, KV
cache, or sampling parameters.

### Speculative decoding with EAGLE-3

```bash
USE_LIGHTHEAD=1 vllm serve InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 \
  --dtype half --max-model-len 8192 --max-num-seqs 32 \
  --compilation-config '{"cudagraph_mode":"PIECEWISE"}' \
  --speculative-config '{"method":"eagle3","model":"BLR2/Eagle3-Qwen3.5-9B","num_speculative_tokens":3,"draft_sample_method":"greedy","rejection_sample_method":"standard"}'
```

Use a stochastic target request (for example temperature 0.6, top-k 20,
top-p 0.95); the draft is greedy. Startup qualification and actual
target/draft replay determine acceleration eligibility.

## Documentation

- [Benchmarks, reproducibility and correctness checks](docs/BENCHMARKS.md)
- [Technical report](docs/TECHNICAL_REPORT.md)
- [Tensor parallel correctness contract](lighthead/integration/tensor_parallel/PROOF.md)
