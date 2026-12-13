# Serving with LightHead

LightHead registers as a general plugin for vLLM 0.34.0. Install it into an existing matching Linux NVIDIA CUDA environment with PyTorch, Triton, Humming, CUDA headers, and a C++ compiler. The PyTorch build must support conditional CUDA graph nodes.

## Speculative decoding (experimental, TP1)

Use vLLM's regular `--speculative-config` option. With standard rejection
sampling, LightHead can accelerate the target LM head for an all-greedy
verification batch (`temperature: 0`) that has no logits processing, grammar
mask, or requested logprobs. The existing head certificate preserves all
maximum-logit ties. vLLM still computes accepted prefixes, correction and bonus
tokens, and the sampled/rejected counts. Other batches use the original target
projection. `LIGHTHEAD_BATCH_SIZES` counts **logits rows** for target verification.
For example, two requests with four drafts each need an M=10 path.

Set `LIGHTHEAD_SPEC_DRAFT=1` to qualify the greedy draft LM head from its own
weights. The draft path counts one row per proposal request. It supports
standalone `draft_model` checkpoints with the reviewed model/head layouts and
the vLLM 0.34 native `Eagle3LlamaForCausalLM` implementation. The EAGLE-3
path selects the best certified candidate directly in the target vocabulary,
including ties in target-token order. A failed certificate calls the original
EAGLE-3 projection and greedy sampler. Probabilistic drafts, local argmax
reduction, adaptive verification, and unsupported layouts use the vLLM path.

Select PIECEWISE CUDA graphs to run the draft sampler outside vLLM's full
draft graph while keeping LightHead's own head graphs. `--enforce-eager` is
also available for a smoke test. With full vLLM draft graph replay, vLLM runs
the original draft projection inside its graph.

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

Use greedy requests with `temperature: 0` and `chat_template_kwargs: {"enable_thinking": false}` for the EAGLE-3 example. The worker's `[LightHead] TP1 speculative draft replay` message confirms that a live proposal reached the draft adapter. The graph can fall back to the full projection if the candidate certificate fails.

LightHead initialization requires `LIGHTHEAD_ACCEPT_RN_ASSUMPTIONS=1`. The head bounds assume round-to-nearest arithmetic and the qualified cuBLASLt and Humming accumulation contracts. Set `LIGHTHEAD_ENABLED=0` to disable the plugin.
