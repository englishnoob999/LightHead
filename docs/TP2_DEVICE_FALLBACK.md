# Experimental TP2 device-only fallback (ordinary FP16 serving)

The synchronous TP2 route reads a gathered packet decision on the CPU before
it can choose the original distributed Native sampler. Even a small transfer
requires all earlier GPU work to finish and can destroy async scheduling overlap.

Opt in via `--tp2-device-fallback` on `scripts/benchmark_serving.py`, or
`LIGHTHEAD_TP2_DEVICE_FALLBACK=1` for the ordinary TP2 vLLM plugin.
The default path is unchanged.

* Each rank stores one additional original FP16 vocabulary shard, transferred
  once at startup by two broadcasts. The full-vocabulary GEMM is **not**
  substituted for the two original shard GEMMs.
* Each actual sampling M is independently qualified against the installed
  distributed head's native 16-bit logits and a forced Native sampler replay.
  This includes actual M smaller than the primary graph bucket: its Native
  fallback graph uses actual M, not the padded shape.
* All primary NCCL nodes remain unconditional. A second, local conditional CUDA
  graph reads the GPU decision, retains the certified token or runs the two
  Native projections and installed filter/Gumbel sampler using the staged
  local request metadata. It contains no NCCL and no host readback.
* Unsupported models/requests/unqualified M use the original synchronous
  path. Admission is derived from replicated scheduler/request metadata and
  qualified shapes; a violation of the admitted local layout is an error,
  never a unilateral change to a different collective. Positive-temperature
  finite top-k, ordinary FP16 no-softcap and Native sampling only for now.
* CUDA events order shared scratch across streams. Both modes return a fresh
  token tensor, not a reference to graph-owned mutable storage.
* Extra VRAM includes one original LM-head shard plus additional captured
  Native sampling scratch. Startup prints peer weight, allocated and reserved
  bytes. Sparse normal-path weight and communication sizes do not change.
* Shadow mode is **untimed**. It additionally forces the GPU Native branch
  every 32 device-route steps on actual request hidden states and checks
  the final token against the distributed Native API on both ranks.

Example (first run same-state shadow, then a regular serving comparison):

```bash
COMMON=(--model InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 --devices 0,1 --tp 2 --dtype half --platform L40S)
python scripts/benchmark_serving.py "${COMMON[@]}" --tp2-device-fallback \
  --tp2-serving-shadow --concurrency 32 --num-prompts 32 --output-len 128 \
  --out runs/tp2_device_shadow
python scripts/benchmark_serving.py "${COMMON[@]}" --tp2-device-fallback \
  --out runs/tp2_device_benchmark
```

The benchmark requires actual replay evidence and records ready shapes, observed
replay counters, forced shadow fallback rows and extra allocated bytes.
GPU performance and correctness must be verified on the deployed vLLM build.
