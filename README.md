# LightHead

LightHead is a vLLM plugin for accelerating the language-model output
projection. It uses low-bit arithmetic to screen candidates and recomputes
the needed logits from the original 16-bit weights. When the certificate
fails, it uses the full projection.

## Install

Use an existing Linux CUDA environment with vLLM 0.34.0, PyTorch with
conditional CUDA graph support, Triton, and Humming.

```bash
python -m pip install --no-deps -e .
```

## Serve

```bash
VLLM_PLUGINS=lighthead LIGHTHEAD_ACCEPT_RN_ASSUMPTIONS=1 \
  vllm serve Qwen/Qwen3-8B --dtype half --tensor-parallel-size 1
```

TP1 can also accelerate the target head during standard greedy speculative
verification. Set `LIGHTHEAD_SPEC_DRAFT=1` to enable the draft head for a
supported standalone draft model or EAGLE-3 checkpoint. See the
[serving guide](docs/PLUGIN.md) for the EAGLE-3 command and CUDA graph settings.
