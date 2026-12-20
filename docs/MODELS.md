# Model compatibility

LightHead accelerates the LM head of a vLLM model. Below, "validated" refers
to published GPU results for a specific checkpoint and runtime configuration.
Reviewed architecture support and geometry eligibility still require GPU
qualification and end-to-end testing for each checkpoint.

## Reviewed model families

| Family | Example or variant | Status |
|---|---|---|
| Qwen3 dense | JunHowie/Qwen3-8B-GPTQ-Int4 | Published FP16 TP1 GPU results on DGX Spark and L40S |
| Qwen3 dense (other sizes) | Qwen3-0.6B (tied embedding) | Reviewed family; experimental tied-head path |
| Qwen3 MoE | Qwen3-30B-A3B | Reviewed; GPU validation needed for each checkpoint |
| Qwen3.5 dense | Qwen3.5-9B | Reviewed canonical and NVIDIA vLLM implementations |
| Qwen3.5 MoE | Qwen3.5-35B-A3B | Reviewed canonical and NVIDIA vLLM implementations |
| Llama | LlamaForCausalLM | Reviewed class; GPU validation needed |
| Qwen3.8-Flash-Next | qwen4_exp | Experimental TP1/TP2 adapter |
| Qwen4 MoE | qwen4_moe | Experimental TP1/TP2 adapter |
| Gemma 4 | Gemma4-26B-A4B-it | Experimental TP1/TP2 adapter with final logit softcap |

See the [published measurements](../README.md#performance-and-correctness) and
[model-specific validation recipes](DEVELOPMENT.md#model-validation).
The [runtime contract](../lighthead/integration/vllm/contract.py) defines the
reviewed model classes and startup checks.

## Requirements for other models

Ordinary performance mode checks the actual loaded head and vLLM runner API,
so an unlisted model family may qualify. Strict, legacy audit and speculative
paths use the reviewed-family and vLLM 0.34.0 contracts. The ordinary path
requires:

- An effective floating FP16/BF16 head with contiguous original weights and
  compatible model dtype, projection geometry and native GEMM arithmetic.
  The body can use GPTQ, other low-bit quantization or a floating dtype.
- Hidden size of at least 256, divisible by 256. Ordinary vocabulary
  geometry is at least 4,096 and divisible by 128.
- Compatible vLLM model-state projection and sampler API, without LM head
  bias, logits-as-input or non-unit logit scale. A compatible positive
  softcap is supported on certain TP1/TP2 paths.
- Successful head and projection probes. For models without a compatible
  final norm, performance mode uses uniform channel-ranking weights.

A tied checkpoint may contain `model.embed_tokens.weight` without a separate
`lm_head.weight`. Performance mode qualifies the actual loaded head; strict
also verifies that head and embedding share the same storage. Original tied
weights are read-only. Tied-head FP16 TP1/TP2 paths require GPU validation.

## Precision and parallelism

| Configuration | Status |
|---|---|
| FP16 TP1 | Published checkpoint-specific benchmark evidence |
| FP16 TP2 | Ordinary performance path with collective fallback |
| BF16 TP1 / TP2 | Experimental ordinary progressive support, enabled in performance mode |
| Strict ordinary | TP1 exact-shape path |
| TP greater than 2 | Experimental greedy speculative target path only |
| Speculative decoding | Greedy target and supported TP1 draft heads; see [serving guide](PLUGIN.md#speculative-decoding-experimental) |

The experimental BF16 domain allows zeros and finite nonzero original weights
and hidden values with magnitude in [2^-45, 2^8], hidden dimension ≤65,536
and stochastic temperature in [2^-20, 2^20]. Unsupported weights disable the
head; out-of-domain hidden states fall back. Native RN/FP32 accumulation and
Humming operand assumptions apply, and BF16 arithmetic is still experimental.
BF16 Lt plans, quantized scale dtype, original-weight hashes and native
recomputation preserve the actual BF16 dtype. Residual sign planes retain FP16
scales and outward metadata. The BF16 inverse-cell radius uses
|c|·2^-7 + 2^-126, with additional FP64 subtraction-rounding allowance.
TP2 BF16 uses the native 16-bit packet layout with BF16 bits.

## Qwen3.5, Qwen3.8 and Qwen4

Qwen3.5 includes the dense and MoE text models and multimodal wrappers in the
canonical and reviewed NVIDIA vLLM implementations.

Qwen3.8-Flash-Next and Qwen4 MoE use the NVIDIA Qwen4Exp model implementation.
Their hyper-connection mixer has no single final norm, so the channel ranking
uses uniform weights while bounds use the actual projection and hidden
states. Qwen4 MoE needs a vLLM build recognizing its registry architecture
(`Qwen4MoeForConditionalGeneration`) and compatible runner APIs.

Ordinary TP1/TP2 has guarded experimental paths for these models. Qwen3.8/Qwen4
speculative acceleration and TP≥4 are unsupported. The GPU/model combination
must be tested.

## Gemma 4

Gemma 4 uses a tied floating embedding/head and a final logit softcap.
The progressive path supports experimental FP16/BF16 ordinary TP1 and TP2
query fallback, including dynamic sampling. LightHead widens the raw cutoff
to preserve rounded softcap ties, qualifies the actual raw and transformed
projection, and applies the reviewed softcap before sampling. Speculative
softcap acceleration is unsupported, and BF16 split low digits are not enabled.

Suggested checkpoints for validation:

| GPU layout | Checkpoint or precision |
|---|---|
| TP1 | `InfiniCloud/gemma-4-26B-A4B-it-GPTQ-INT4-G64` (floating head) |
| TP2 | `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` |
| TP2 alternative | `google/gemma-4-26B-A4B-it` (BF16, if memory permits) |

The GPTQ G64 example cannot load with stock Marlin TP2 because its shared MLP
down-projection K=2112 yields 1056 channels per shard, which is not divisible
by 64. Use a compatible checkpoint/backend without modifying the checkpoint's
quantization group size.

The offline Gemma 4 benchmark uses `language_model_only=True` for both engines
and the same-state arm. This avoids unused media encoder budgets. Live
multimodal serving retains vLLM's behavior. These Gemma 4 examples require
GPU validation before interpreting speed or coverage.
