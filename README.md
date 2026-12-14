# LightHead — fast LM head for vLLM

LightHead is a training-free, calibration-free vLLM plugin that accelerates
the language model's output projection. It uses INT5 to screen the vocabulary,
then recomputes the remaining logits using the checkpoint's original 16-bit
LM-head weights. The checkpoint requires no changes.

- **Up to 1.28× end-to-end throughput** on NVIDIA DGX Spark compared with vLLM without Qrita (**+28.08%**).
- **Up to +26.79% throughput** on DGX Spark compared with vLLM with Qrita.
- **744/744 evaluated sequences matched token-for-token** against the Qrita-disabled vLLM reference across DGX Spark and NVIDIA L40S.

**DGX Spark · Qwen3-8B-GPTQ-Int4 · vLLM 0.34.0 · TP=1 · concurrency 1**

```text
End-to-end throughput (tok/s)
vLLM without Qrita   ████████████████████       39.09
vLLM with Qrita      ████████████████████       39.48
LightHead            █████████████████████████  50.06
```

[Full benchmark results](#performance-and-correctness) ·
[Technical report](docs/TECHNICAL_REPORT.md)

## Quick start

Install into a matching CUDA environment with vLLM 0.34.0, PyTorch with
conditional CUDA graphs, Triton, FlashInfer, and Humming Native.

```bash
python3 -m pip install --no-deps -e .

USE_LIGHTHEAD=1 \
  vllm serve JunHowie/Qwen3-8B-GPTQ-Int4 --dtype half --max-num-seqs 16
```

`USE_LIGHTHEAD=1` enables the plugin and accepts its arithmetic assumptions.
Ordinary FP16 sampling acceleration supports TP=1 and TP=2. For experimental BF16 at TP=1,
larger batch shapes, and model compatibility, see the [serving guide](docs/PLUGIN.md).

### Speculative decoding with EAGLE-3

This example enables LightHead on the target and draft heads at TP=1.
Use greedy requests (`temperature: 0`) for target acceleration.
With TP=2 or higher, LightHead can accelerate the greedy target head on
compatible models. See [multi-GPU serving](docs/PLUGIN.md#speculative-decoding-experimental).

```bash
CUDA_VISIBLE_DEVICES=0 USE_LIGHTHEAD=1 \
LIGHTHEAD_SPEC_DRAFT=1 vllm serve Qwen/Qwen3-8B --dtype half --tensor-parallel-size 1 \
  --max-model-len 2048 --max-num-seqs 1 \
  --compilation-config '{"cudagraph_mode":"PIECEWISE"}' \
  --speculative-config '{"method":"eagle3","model":"RedHatAI/Qwen3-8B-speculator.eagle3","num_speculative_tokens":3,"draft_sample_method":"greedy","rejection_sample_method":"standard"}'
```

## Performance and correctness

Both benchmarks use Qwen3-8B-GPTQ-Int4, vLLM 0.34.0, and TP=1. Throughput is
the mean of three timed runs per configuration. Token agreement compares the
744 generated sequences (372 per GPU, including repeated workloads) against
the Qrita-disabled vLLM reference.
[Benchmark setup and verification commands](docs/DEVELOPMENT.md#reported-tp1-results)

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

## How it works

1. Use Humming Native INT5 for a fast approximate projection over the full vocabulary.
2. Use error bounds and up to three 1-bit residual refinement stages to eliminate
   tokens that cannot affect sampling.
3. Recompute the remaining logits from the original 16-bit weights. If the
   candidate or sampler check fails, run the full native-precision head.

The full-vocabulary pass uses low-bit arithmetic, and the 16-bit pass usually
projects only a small set of candidates. See the [technical report](docs/TECHNICAL_REPORT.md)
for the algorithm and [error bounds](docs/bounds_directed_proof.md).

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
