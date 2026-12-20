# TP2 startup diagnostics (research benchmark)

Use this when the first run of a new Native shape is much slower than a
subsequent run. This is an opt-in diagnostic, not a performance optimization.
It does not insert GPU events into a Head CUDA Graph, enable stage-count
kernels, or change screening, rescore, threshold or sampling policy.

Create a fresh Native settings cache, then reuse it verbatim:

```bash
mkdir -p runs
BASE=$(mktemp -d runs/gemma4_tp2_startup_XXXXXX)
for phase in cold warm; do
  CUDA_VISIBLE_DEVICES=0,1 python scripts/benchmark_speed.py \
    --model RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic \
    --linear-backend auto --tp 2 --dtype bfloat16 \
    --batch-sizes 32 64 --max-m 64 --head-shapes $(seq 1 16) 32 64 \
    --progressive-base-bits 7 --tp2-query-fallback \
    --tp2-query-mode direct_fused_global --fixed-m \
    --input-len 128 --output-len 128 --waves 1 --max-model-len 1024 \
    --stock-repeats 1 --speed-repeats 1 --assume-rn \
    --startup-diagnostics --native-cache-dir "$BASE/native" \
    --out "$BASE/$phase" || break
done
python scripts/summarize_startup_diagnostics.py "$BASE/cold" "$BASE/warm"
```

The isolated directory is for Native qualification records only. The default
asset cache, model cache and existing Native cache are not deleted. Check the
actual `native_fresh_ms` and `native_cache_hit_ms` columns, not just the run
names. Source changes can invalidate previously qualified records.

Outputs per run:

- `speed.csv`, `fallback_summary.csv`: normal E2E measures with the monitor on.
- `startup_waves.csv`: every warmup and measured wave; per-rank Python-level
  execute and Graph replay calls.
- `startup_memory.csv`: per-rank allocator and device memory snapshots, Native
  record SHA256/capacity, fresh/hit status, and timestamps.
- `startup_stages.csv`: Native qualification and individual Shape startup
  durations, memory deltas, allocator retry/OOM deltas.
- `startup_gpu_waves.csv`: GPU clock, memory clock, temperature, power,
  utilization and device-memory min/mean/max during each wave.
- `engines/<mode>/gpu_telemetry.csv` (or the per-C worker directory):
  raw nvidia-smi samples at nominal 250 ms over the entire run.
- `startup_phases.jsonl`, `startup_rank*.jsonl`, `graph_log.txt` inside the
  engine directory: raw driver phases, worker snapshots and relevant vLLM log
  lines. GPU telemetry errors are recorded separately; the benchmark can still
  complete if nvidia-smi is missing or unsupported.

Replay counts are successful Python calls grouped by caller module, not GPU
trace events, and do not see direct C++ or other graph launch mechanisms.
Zero counts alone cannot establish that vLLM was running eager. Device index
in nvidia-smi is physical; use UUIDs to associate it with CUDA rank snapshots.
Telemetry is sampled, not a kernel profiler; short intervals can have no
samples. Diagnostics add Python bookkeeping and external polling, so repeat
normal throughput measurements separately if necessary. This experiment
does not reset driver, OS, compiler or model caches; only Native cache state
is deliberately varied.
