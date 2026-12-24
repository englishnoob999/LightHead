# HTTP serving benchmark

Compare LightHead with the installed vLLM native Triton top-k/top-p sampler
using OpenAI-compatible HTTP requests. This is a throughput comparison, not a
same-state token-agreement test. The [offline results](BENCHMARKS.md) and
[verification instructions](DEVELOPMENT.md) remain separate.

## Method

- Non-speculative decoding, temperature 0.6, top-k 20, top-p 0.95.
- Spec-Bench, 128 requests, max output 256 tokens, concurrency 1/16/32/64.
- Three repetitions per arm and concurrency, using median output token/s.
  Record the range and request count; retain the original client/server logs.
- Both timed arms use the same server command, CUDA Graph mode
  `FULL_AND_PIECEWISE`, capture sizes, async scheduling, cache budgets,
  checkpoint revision, dtype, device(s) and client parameters.
- Both use `VLLM_USE_FLASHINFER_SAMPLER=0`. The stock arm runs with
  `USE_LIGHTHEAD=0`; the accelerated arm with `USE_LIGHTHEAD=1`.
- Before the measured servers, a separate **untimed** stock server observes
  real full-vocabulary CUDA Triton top-k/top-p calls with both masks. It records
  the source fingerprint, shapes and whether the call was captured in a CUDA
  Graph. The witness is absent from both timed servers.
  If the installed implementation explicitly identifies itself as Qrita in
  source, report Qrita; otherwise report native Triton top-k/top-p. A shape
  without dispatch evidence is marked unverified Stock, not Qrita.
- The LightHead startup log records ready shapes. This confirms qualification,
  not a measured fast-path rate or exact sample agreement.
- The harness starts and stops its own servers sequentially, never a pre-existing
  server. Stop any existing server on port 8000 before launching it, or choose
  another `--port`. The run directory must be new to avoid overwriting results.

## Pilot (L40S TP1)

From the repository root in your vLLM container:

```bash
git pull --ff-only
python -m pip install -e . --no-deps

python scripts/benchmark_serving.py \
  --model InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 \
  --devices 0 --tp 1 --dtype half --base-bits 5 \
  --kv-cache-gib 8 --gpu-memory-utilization 0.9 \
  --platform L40S --out runs/server_l40s/qwen35_9b_tp1
```

The default concurrency list and repeat count are as listed above. Use
`--concurrency 1 16 32` for a smaller pilot if memory is limited; record
that change and do not mix the results with a C64-capacity server run. A
pinned HF revision is resolved from the config when possible, without
replacing the original model name in the reports. Local model paths remain
supported. Optional flags are shown by `--help`.

### LightHead-only retest

To ablate the coarse precision without repeating the unchanged Stock arm,
reuse the completed run with the same server, device, checkpoint and workload:

```bash
python scripts/benchmark_serving.py \
  --model InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 \
  --devices 0 --tp 1 --dtype half --base-bits 7 \
  --kv-cache-gib 8 --gpu-memory-utilization 0.9 \
  --platform L40S --reuse-stock runs/server_l40s/qwen35_9b_tp1 \
  --out runs/server_l40s_int7/qwen35_9b_tp1
```

This skips both Stock startup and its untimed witness, copies the existing
Stock measurements and dispatch evidence, and records their provenance in
the new manifest. A changed workload, checkpoint, native sampler environment,
or server configuration requires a fresh Stock run. Use a new output directory.
For final controlled comparisons, prefer freshly measured pairs.

## Measurement matrix

Use the same helper for each checkpoint and device configuration. GPU memory
budgets are the starting values used in the earlier experiments, not a
guarantee that every server graph will fit. If a budget must be adjusted,
restart **both** timed arms with the adjusted settings and a new output
directory. Do not silently compare different cache or scheduler settings.

```bash
bench_server() {
  local devices=$1 tp=$2 model=$3 dtype=$4 bits=$5 kv=$6 util=$7 platform=$8 run=$9
  python scripts/benchmark_serving.py \
    --model "$model" --devices "$devices" --tp "$tp" \
    --dtype "$dtype" --base-bits "$bits" \
    --kv-cache-gib "$kv" --gpu-memory-utilization "$util" \
    --platform "$platform" --out "$run"
}
```

### L40S TP1

```bash
bench_server 0 1 InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 half 5 8 0.9 L40S runs/server_l40s/qwen35_9b_tp1
bench_server 0 1 RedHatAI/Qwen3.8-27B-INT4 bfloat16 7 12 0.9 L40S runs/server_l40s/qwen38_tp1
bench_server 0 1 google/gemma-4-E4B-it-qat-w4a16-ct bfloat16 7 4 0.9 L40S runs/server_l40s/gemma4_e4b_tp1
bench_server 0 1 QuantTrio/Qwen3.6-35B-A3B-AWQ half 5 8 0.9 L40S runs/server_l40s/qwen36_tp1
bench_server 0 1 axteam/gemma-4-26B-A4B-it-AWQ-4bit bfloat16 7 8 0.9 L40S runs/server_l40s/gemma4_awq_tp1
```

### L40S TP2

```bash
bench_server 0,1 2 InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 half 5 8 0.9 L40S runs/server_l40s/qwen35_9b_tp2
bench_server 0,1 2 RedHatAI/Qwen3.8-27B-INT4 bfloat16 7 4 0.6 L40S runs/server_l40s/qwen38_tp2
bench_server 0,1 2 google/gemma-4-E4B-it-qat-w4a16-ct bfloat16 7 4 0.9 L40S runs/server_l40s/gemma4_e4b_tp2
bench_server 0,1 2 QuantTrio/Qwen3.6-35B-A3B-AWQ half 5 4 0.6 L40S runs/server_l40s/qwen36_tp2
bench_server 0,1 2 axteam/gemma-4-26B-A4B-it-AWQ-4bit bfloat16 7 8 0.9 L40S runs/server_l40s/gemma4_awq_tp2
```

### DGX Spark TP1

Use the 0.75 unified-memory budget from the earlier Spark run. The Gemma 26B
GPTQ checkpoint below is distinct from the L40S AWQ checkpoint; do not
present it as a matched checkpoint cross-hardware comparison.

```bash
bench_server 0 1 InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 half 5 8 0.75 Spark runs/server_spark/qwen35_9b_tp1
bench_server 0 1 RedHatAI/Qwen3.8-27B-INT4 bfloat16 7 12 0.75 Spark runs/server_spark/qwen38_tp1
bench_server 0 1 google/gemma-4-E4B-it-qat-w4a16-ct bfloat16 7 4 0.75 Spark runs/server_spark/gemma4_e4b_tp1
bench_server 0 1 QuantTrio/Qwen3.6-35B-A3B-AWQ half 5 8 0.75 Spark runs/server_spark/qwen36_tp1
bench_server 0 1 InfiniCloud/gemma-4-26B-A4B-it-GPTQ-INT4-G64 bfloat16 7 8 0.75 Spark runs/server_spark/gemma4_gptq_tp1
```

## Outputs and aggregation

```bash
cat runs/server_l40s/qwen35_9b_tp1/summary.csv
python scripts/summarize_serving.py runs/server_l40s
python scripts/summarize_serving.py runs/server_spark
```

Each output directory contains:

- `manifest.json`: model name, settings, software versions, GPU information,
  pinned config fingerprint, and exact server arguments.
- `qrita_evidence.json`: untimed sampler dispatch and attribution.
- `speed.csv`: each repetition, including output throughput, TTFT and TPOT.
- `summary.csv`: per-C medians, min/max, gain and sampler/qualification status.
- `stock/`, `lighthead/`, `witness/`: raw server/client logs.

Only finished paired runs are included in the cross-model summary. Keep the
same-state correctness tests separate from HTTP throughput measurements.
