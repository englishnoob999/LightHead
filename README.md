# LightHead

**Approximate to search. Recompute to sample.**

LightHead is a training-free, calibration-free vLLM plugin that accelerates
language model output projection without modifying the original checkpoint.
Unlike direct LM head quantization, it uses low-bit computation to screen
sampling candidates and recomputes the required logits from the original
16-bit weights. Inconclusive candidate or sampling certificates trigger a full
native-precision fallback.

- **12.46–13.86% higher mean end-to-end throughput** vs. vLLM w/ Qrita on NVIDIA L40S (14.20–17.39% vs. vLLM w/o Qrita).
- **100% observed end-to-end token and text agreement** with vLLM w/o Qrita across 15 timed comparisons (110,592/110,592 tokens; 372/372 sequences).
- **100% observed same-state sampled-token agreement** (36,864/36,864, earlier private-workspace run).
- **99.00% fast-path coverage** in same-state verification.
- Automatic initialization and caching, dynamic M=1–16, and TP1/TP2 support.

## Performance & Correctness

| Concurrency | vLLM w/o Qrita (tok/s) | vLLM w/ Qrita (tok/s) | LightHead (tok/s) | Gain vs. Qrita | Gain w/o Qrita | E2E token agreement¹ |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 123.69 | 124.31 | 141.25 | +13.62% | +14.20% | 100% |
| 2 | 181.41 | 184.86 | 210.49 | +13.86% | +16.03% | 100% |
| 4 | 296.27 | 304.48 | 345.83 | +13.58% | +16.73% | 100% |
| 8 | 518.93 | 539.09 | 609.10 | +12.99% | +17.37% | 100% |
| 16 | 932.07 | 972.93 | 1094.17 | +12.46% | +17.39% | 100% |

¹ Agreement against vLLM w/o Qrita (PyTorch top-k/top-p); all 372 generated sequences also matched exactly. LightHead uses compact sampling with the same reference semantics. vLLM w/ Qrita uses the standard Qrita sampler in this profile.

*Qwen3-8B-GPTQ-Int4, NVIDIA L40S, TP1, vLLM 0.34.0; dynamic offline batching, up to 128 input and 512 output tokens, four waves. All three configurations use the same benchmark settings, with FlashInfer sampling disabled, `VLLM_ENABLE_V1_MULTIPROCESSING=0` and Batch Invariance disabled. LightHead uses qualified cuBLASLt and shared workspace. Throughput and gains use the mean of three timed runs per configuration; startup and warmup are excluded.* See [benchmark details](docs/DEVELOPMENT.md#reported-tp1-results).

## How it works

1. Compute an approximate full-vocabulary projection using Humming Native INT5.
2. Use error bounds and up to three one-bit residual refinement stages to screen candidates.
3. Recompute the necessary logits from the original 16-bit weights.
4. Sample from the compact candidates if the certificates pass; otherwise use the full native head.

The low-bit projection is used for search; sampling uses recomputed native-precision logits.

For the algorithm, mathematical certificate, candidate reduction and evaluation, see the [Technical Report](docs/TECHNICAL_REPORT.md).

## Quick start

Requires a matching vLLM 0.34.0 / PyTorch / CUDA / Triton / FlashInfer /
Humming Native environment, CUDA headers, a C++ compiler and conditional CUDA graphs.
Tested on NVIDIA L40S. Read the [numerical assumptions](docs/bounds_directed_proof.md)
before opting in.

```bash
python3 -m pip install --no-deps -e .

export VLLM_PLUGINS=lighthead
export LIGHTHEAD_ACCEPT_RN_ASSUMPTIONS=1

vllm serve JunHowie/Qwen3-8B-GPTQ-Int4 \
  --dtype half \
  --max-num-seqs 16
```

No manual asset preparation or separate model directory is required. Pass the
Hugging Face repository ID directly; the evaluation scripts reuse the standard
Hugging Face cache and download missing checkpoint files if needed. For ordinary
vLLM serving, Hugging Face model loading uses the same cache.

Eligible requests use LightHead's compact sampler with dynamic sampling parameters and automatic
fallback. Ordinary serving does not globally disable Qrita or FlashInfer; bypassed requests retain the original vLLM sampler. See [serving and compatibility](docs/PLUGIN.md) for the supported
configurations and sampler behavior.

### Speculative decoding (experimental, TP1)

Run Qwen3-8B with its trained EAGLE-3 speculator on one GPU. This example enables
LightHead on both the target verification head and the draft head.

```bash
export CUDA_VISIBLE_DEVICES=0
export VLLM_PLUGINS=lighthead
export LIGHTHEAD_ACCEPT_RN_ASSUMPTIONS=1
export LIGHTHEAD_SPEC_DRAFT=1

vllm serve Qwen/Qwen3-8B --dtype half --tensor-parallel-size 1 \
  --max-model-len 2048 --max-num-seqs 1 \
  --compilation-config '{"cudagraph_mode":"PIECEWISE"}' \
  --speculative-config '{"method":"eagle3","model":"RedHatAI/Qwen3-8B-speculator.eagle3","num_speculative_tokens":3,"draft_sample_method":"greedy","rejection_sample_method":"standard"}'
```

Send a greedy request with thinking disabled for this checkpoint.

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen3-8B",
    "messages": [
      {
        "role": "user",
        "content": "Explain how binary search works."
      }
    ],
    "chat_template_kwargs": {
      "enable_thinking": false
    },
    "temperature": 0,
    "max_tokens": 128
  }'
```

`PIECEWISE` keeps the draft sampler outside vLLM's full draft CUDA graph so
LightHead can run its own head graph. Look for
`[LightHead] TP1 speculative draft replay` after a request to confirm the draft
adapter was invoked. See the [serving guide](docs/PLUGIN.md#speculative-decoding-experimental-tp1)
for supported layouts and fallback behavior.

### Precision and batch sizes

- **FP16:** LightHead can accelerate eligible heads at TP=1 or TP=2.
- **BF16:** LightHead acceleration is experimental and available at TP=1
  with `LIGHTHEAD_EXPERIMENTAL_BF16=1`. A BF16 TP=2 engine runs with stock
  vLLM, including when the LightHead plugin is enabled.
- **Batch size:** LightHead qualifies exact LM-head row counts. The default
  covers up to 16 rows per step. Set `LIGHTHEAD_MAX_M=64` to opt in to larger
  shapes such as 32 and 64 rows. Steps whose row count was not qualified use
  the stock vLLM head. The vLLM scheduler uses `--max-num-seqs`.

See the [serving guide](docs/PLUGIN.md#experimental-head-coverage) for BF16
requirements, tied embeddings, and the shapes selected by default.

### Docker and existing model cache

From the repository root on the host (adjust `HF_CACHE_DIR` if your cache is
stored elsewhere):

```bash
export HF_CACHE_DIR="${HF_CACHE_DIR:-${HF_HOME:-$HOME/.cache/huggingface}}"
docker compose up -d --wait
docker compose exec lighthead bash
```

Compose mounts that directory at `/root/.cache/huggingface` inside the
container. No separate checkpoint copy or `/models` mount is needed. If the
model is already fully cached and you want to avoid network access, set
`HF_HUB_OFFLINE=1` and `LIGHTHEAD_HF_LOCAL_ONLY=1` in the host shell before
starting Compose (or export them inside the container before running the
commands). The Docker image must also be available locally for offline startup;
set `LIGHTHEAD_PULL_POLICY=never` if needed. For more details, see the
[container setup](docs/DEVELOPMENT.md#container-optional).

## Evaluation

After installation, run these commands from the repository root. No running
server or Quick Start exports are required. Both use the documented
[reference settings](docs/DEVELOPMENT.md#reference-settings).

### Performance Benchmark

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 CUDA_VISIBLE_DEVICES=0 \
python3 scripts/benchmark_speed.py \
  --model JunHowie/Qwen3-8B-GPTQ-Int4 \
  --assume-rn --out runs/qrita_tp1 --tp 1 --compare-qrita \
  --batch-sizes 1 2 4 8 16 --max-model-len 1024 \
  --input-len 128 --waves 4 --output-len 512 \
  --vanilla-repeats 3 --speed-repeats 3
```

`qrita_comparison.csv` reports mean throughput and gains for all three configurations. `summary.csv` reports end-to-end token/text agreement against vLLM w/o Qrita. Omit `--compare-qrita` for the two-configuration benchmark. Use a new output directory for each benchmark.

### Correctness Verification

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 CUDA_VISIBLE_DEVICES=0 \
python3 scripts/verify_same_state.py \
  --from-run runs/qrita_tp1 --out runs/verify_tp1 \
  --batch-sizes 1 2 4 8 16 --assume-rn --audit-head
```

Reuses the benchmark workload and compares LightHead against the full native
reference within the same sampling call, using identical hidden states and
sampling inputs. The detailed Head audit checks error bounds, seed values,
candidate containment, retained FP16 logits, filtered logits and token/route
agreement on attempted steps. This diagnostic is untimed. Results are saved
in `accuracy.csv` and `accuracy.json`.

## Numerical guarantees

Candidate containment is certified under documented arithmetic assumptions.
The fast path uses qualified partial FP16 GEMM. In a separate earlier experiment
with private workspace, same-state verification observed 36,864/36,864 matching sampled tokens, zero Head audit errors and
36,497 fast-path tokens.

See the [error-bound proof](docs/bounds_directed_proof.md) for the numerical
contract and [developer diagnostics](docs/DEVELOPMENT.md) for reproducibility tests.

## Documentation

- [Technical report](docs/TECHNICAL_REPORT.md)
- [Serving and compatibility](docs/PLUGIN.md)
- [Evaluation, repeat measurements and diagnostics](docs/DEVELOPMENT.md)
- [TP2 evaluation](docs/TP2_EVALUATION.md)
- [Error-bound proof](docs/bounds_directed_proof.md)
- [Metadata proof](docs/core_metadata_proof.md)
