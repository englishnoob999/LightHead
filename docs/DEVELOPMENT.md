# Development and evaluation

For ordinary vLLM serving, see [PLUGIN.md](PLUGIN.md). The commands below run
controlled development measurements and correctness checks.

## Container (optional)

Docker Compose 2.30 or newer and NVIDIA Container Toolkit are required.
The single container exposes all GPUs and installs LightHead on startup.
Compose also prepares the installed vLLM release's benchmark dependencies
and downloads the pinned Spec-Bench dataset to `/workspace/spec_bench.jsonl`
if absent. The CUDA/PyTorch/vLLM/Humming stack is preserved. Existing data
and dependencies are reused; package downloads are cached in `./cache/pip`.

```bash
export HF_CACHE_DIR="${HF_CACHE_DIR:-${HF_HOME:-$HOME/.cache/huggingface}}"
docker compose up -d --wait
docker compose exec lighthead bash
```

Select devices per command with `CUDA_VISIBLE_DEVICES` (one for TP1, two
for TP2). The Hugging Face cache is mounted from the host; no `/models`
mount is needed. The host cache root must contain the `hub/` directory.
If `HF_HUB_CACHE` points to a separate custom directory on the host, adjust
the Compose mount to use that cache rather than assuming the default layout.
For cache-only evaluation, export `HF_HUB_OFFLINE=1` and
`LIGHTHEAD_HF_LOCAL_ONLY=1` before starting Compose or inside the container.
Use `LIGHTHEAD_PULL_POLICY=never` before starting Compose to prohibit image pulls.
To avoid benchmark package and dataset downloads as well, set
`LIGHTHEAD_PREPARE_BENCH=0` (skip setup) or `LIGHTHEAD_BENCH_OFFLINE=1`
(require already installed dependencies and a local dataset).
After pulling these changes, recreate an existing container once with
`docker compose up -d --force-recreate --wait`. The benchmark is then
available through `vllm bench serve` with `--dataset-name spec_bench
--dataset-path spec_bench.jsonl`.

## Benchmark

Set `VLLM_ENABLE_V1_MULTIPROCESSING=0` for independent token comparisons.
Both benchmark scripts reject an unset or enabled value by default. If a
runtime requires multiprocessing, pass `--allow-multiprocessing` for
throughput-only measurement. Token agreement is still reported, and the
override is recorded in the manifest.

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 CUDA_VISIBLE_DEVICES=0 python3 scripts/benchmark_speed.py \
  --model JunHowie/Qwen3-8B-GPTQ-Int4 --out runs/e2e_tp1 --tp 1 \
  --batch-sizes 1 2 4 8 16 --max-model-len 1024 --waves 4 --output-len 512

VLLM_ENABLE_V1_MULTIPROCESSING=0 CUDA_VISIBLE_DEVICES=0,1 python3 scripts/benchmark_speed.py \
  --model JunHowie/Qwen3-8B-GPTQ-Int4 --out runs/e2e_tp2 --tp 2 \
  --batch-sizes 1 2 4 8 16 --max-model-len 1024 --waves 4 --output-len 512
```

Model IDs and local checkpoint paths are accepted. The controller resolves the
model once through the standard Hugging Face cache. Set `MODEL_REVISION` to
select a model revision, and `HF_HUB_OFFLINE=1` or `LIGHTHEAD_HF_LOCAL_ONLY=1`
to require a complete cached snapshot.

One Stock and one LightHead engine are reused across concurrency settings by
default. Use `--per-c-engine` to isolate each case and restore the older
per-C capacity policy. Benchmarks use equal output lengths by default to
isolate the requested decode batch sizes (`--fixed-m`). Capture shapes
default to the tested concurrency values, and `--head-shapes` can override
them. The default `--max-m` is the largest requested concurrency. Choose a fresh output
directory for each invocation.

### Reference settings

The current benchmark defaults to checkpoint-native FP16/BF16
(`--dtype auto`), automatic vLLM linear backend (`--linear-backend auto`),
one measured wave and one repeat per arm. It uses the controlled reference
profile for both engines: PP1, native PyTorch sampling, synchronous scheduling,
disabled prefix caching and batch-sharded sampling, disabled Batch Invariance
and FlashInfer sampling, and FULL_DECODE_ONLY CUDA graphs. Defaults include
GPU memory utilization 0.60, a 4 GiB KV cache, temperature 0.6, top-k 20,
top-p 0.95 and explicit request seeds. Use the exact same checkpoint, dtype,
backend and workload in paired arms.

The controller clears inherited LightHead and reproducibility settings and
configures both engines. Stock and LightHead apply the reference sampler and
matmul precision settings immediately before model loading. Ordinary Stock
uses that same initialization in timed and traced runs. The benchmark records
effective precision per rank and rejects comparisons with different settings. Performance mode accepts the RN assumptions by
default; strict requires explicit `--assume-rn`. Ordinary serving retains
its independent sampler/scheduling settings.

The original published benchmark selected FP16 and Marlin explicitly and
disabled multiprocessing. Startup, warmup, diagnostics, loading and
qualification are outside measured generation time.

### Controlled Qrita comparison (TP1)

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 CUDA_VISIBLE_DEVICES=0 \
python3 scripts/benchmark_speed.py \
  --model JunHowie/Qwen3-8B-GPTQ-Int4 --tp 1 --dtype half \
  --linear-backend marlin --compare-qrita --batch-sizes 1 2 4 8 16 \
  --input-len 128 --output-len 512 --max-model-len 1024 --waves 4 \
  --stock-repeats 3 --speed-repeats 3 --assume-rn \
  --out runs/qrita_tp1
```

Add `--compare-qrita` to the combined benchmark and set
`VLLM_ENABLE_V1_MULTIPROCESSING=0` for all three arms. The Qrita arm runs in its
own process with `VLLM_PLUGINS=''` and `LIGHTHEAD_ENABLED=0`. It shares the
same workload, engine sizes, precision flags, Marlin configuration, CUDA graph
mode and sampling parameters as the other arms; FlashInfer is disabled in all
three to isolate the Qrita comparison. This is not an unrestricted default-vLLM
or online serving measurement. Active top-k and top-p are required.

The Qrita baseline uses the original vLLM Triton top-k/top-p dispatch.
Compatibility is determined by the installed dispatch API and witnessed
execution rather than a fixed release number. Vendor builds without Qrita
attribution are identified as native Triton in the witness metadata; the
legacy comparison column names are retained. A
forwarding-only witness records calls during initialization/capture and each
case's untimed warmup; the original function is restored before timing. If no
applicable Qrita dispatch is witnessed, the comparison fails rather than
reporting an unverified Qrita result. Evidence is saved in each
`c*/qrita*/qrita_evidence.json`. The witness is not a per-token trace.

Qrita repeats use `--vanilla-repeats`. `qrita_comparison.csv` compares arithmetic
mean throughput across repeats in each arm, unlike `summary.csv` which retains
the original first-PyTorch-run baseline and individual LightHead repeats.
`MATCH` / `UNMATCH`, `--require-match`, and same-state verification refer only
to the PyTorch reference. Qrita and PyTorch can implement filtering differently;
cross-sampler token equality is not used as a correctness gate. All three arms
run fresh in the same invocation, in PyTorch, LightHead, Qrita order. GPU clock
or thermal drift may affect sequential measurements.

### Reported TP1 results

The README reports the DGX Spark and L40S three-arm benchmarks, with three timed
runs per configuration (arithmetic mean throughput). The Qrita-enabled arm
uses the standard Qrita sampler for this controlled profile, not unrestricted
default serving settings. The equality reference is vLLM w/o Qrita. The table below contains the L40S
results. See the [README](../README.md#performance-and-correctness) for DGX Spark.

| C | vLLM w/o Qrita (tok/s) | vLLM w/ Qrita (tok/s) | LightHead (tok/s) | Gain vs. Qrita | Gain w/o Qrita | LightHead token agreement | Exact sequences |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 123.69 | 124.31 | 141.25 | +13.62% | +14.20% | 6144/6144 | 12/12 |
| 2 | 181.41 | 184.86 | 210.49 | +13.86% | +16.03% | 9216/9216 | 24/24 |
| 4 | 296.27 | 304.48 | 345.83 | +13.58% | +16.73% | 15360/15360 | 48/48 |
| 8 | 518.93 | 539.09 | 609.10 | +12.99% | +17.37% | 27648/27648 | 96/96 |
| 16 | 932.07 | 972.93 | 1094.17 | +12.46% | +17.39% | 52224/52224 | 192/192 |

All 15 LightHead comparisons against Stock run 1 matched token IDs and decoded
text (110,592/110,592 tokens, 372/372 sequences). All ten additional Stock
comparisons against Stock run 1 also matched (73,728/73,728 tokens, 248/248
sequences). These are repeated comparisons, not unique prompts. The three-arm
gains use mean throughput, whereas the per-repeat summary uses Stock run 1.
Qrita token equality was not evaluated as a correctness criterion.

Earlier per-repeat and shared-workspace results (including observed mismatches
in older multiprocessing runs) are preserved in
[TP1 research results](research/TP1.md#historical-tp1-results).

## Benchmark results

| Artifact | Purpose |
|---|---|
| `summary.csv` | Throughput, relative gain, token/sequence agreement and coverage |
| `speed.csv` | Measured throughput for each repeat |
| `accuracy.csv`, `token_comparison.json`, `status.csv` | Observed comparisons and diagnostic status |
| `fallback_summary.csv`, `fallback.json` | Coverage and fallback routes |
| `fallback_by_shape.csv` | Actual M, capture M, padded steps/rows and route counts |
| `startup.json`, `result.json`, worker logs | Qualification, memory, per-rank and engine details |
| `qrita_comparison.csv` | Mean throughput across three-arm repeats when Qrita is enabled |

The timed runs save token IDs and decoded text so independent E2E agreement
can be checked without another model run. The baseline is Stock run 1 for
each C. Add `--stock-repeats 2` to observe Stock repeatability, and
`--require-match` to exit 2 on a mismatch or incomplete fast-path coverage.
An otherwise completed timing run can report a mismatch and still have
valid throughput. Inspect the diagnostic status (`MATCH_OBSERVED`, `MATCH_NO_STOCK_REPEAT`,
`STOCK_NONDETERMINISTIC`, `MISMATCH`, `INCOMPLETE`) and
compare same hidden states to investigate head correctness.

Coverage counts actual output rows. The historical compact-fast metric
excludes TP1 native-sampler rescue even though it avoids a dense head.
`dense_head_pct_of_attempted` counts only rows using a full head, including
local dense rescue. Unattempted tokens are reported separately; M=0 scheduler
bypasses count steps. TP1 reports head rejection, split ties and sampler
rejection separately; TP2 legacy uses a global route. Rank-local candidate
counters must not be interpreted as independent generated tokens.
`padding_rows` counts dummy computation; padded rows do not count as outputs.
A matching run with all fallbacks does not establish acceleration.

## Correctness diagnostics

For controlled TP1 runs, expect exact E2E token and text agreement when
Stock repeats agree. For TP2 with multiple requests, check
[accuracy and reproducibility](research/TP2.md#accuracy-and-reproducibility)
before interpreting an E2E mismatch. Match checkpoint, dtype, backend,
workload, request seeds and effective precision between arms.

`verify_same_state.py` checks the original Native Head and LightHead on identical
live hidden states and sampling inputs. This is a diagnostic, not a throughput
measurement or an unconditional proof. `trace_divergence.py` investigates first divergences; the combined benchmark already checks independent E2E agreement.

```bash
CUDA_VISIBLE_DEVICES=0 python3 scripts/verify_same_state.py \
  --model JunHowie/Qwen3-8B-GPTQ-Int4 --assume-rn --out runs/same_state_tp1 \
  --tp 1 --batch-sizes 16 --max-model-len 1024 --waves 4 --output-len 512
```

For the ordinary TP1 FP16 dynamic sampling path (including direct-token
certification and small Native rescue), use the explicit diagnostic switch:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/verify_same_state.py \
  --model InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 --dtype half --tp 1 \
  --batch-sizes 16 32 --max-m 32 --fixed-m --input-len 1024 \
  --output-len 256 --waves 2 --max-model-len 8192 \
  --gpu-memory-utilization 0.9 --kv-cache-memory-bytes 8589934592 \
  --temperature 0.6 --sample-k 20 --top-p 0.95 --assume-rn \
  --verify-dynamic-sampling --out runs/verify_dynamic_sampling
```

This uses the serving sampler in the untimed offline trace harness, not
the server scheduler. Verify Native agreement, `dynamic_sampling` and
positive `direct_token_rows`. No direct-token execution means INCOMPLETE,
not a claim of dynamic direct-path verification. Do not use
`--audit-head` for this check; strict audit selects a different path.

To reuse the exact source benchmark configuration and run same-state checks:

```bash
CUDA_VISIBLE_DEVICES=0 python3 scripts/verify_same_state.py \
  --from-run runs/e2e_tp1 --out runs/audit_tp1 --assume-rn
```

Use `--audit-head` for the detailed TP1 audit of bounds, seed values,
containment, retained native logit bits, filtered logits and token/route checks.
It selects strict mode (vLLM 0.34.0), aborts on discrepancy and writes
`mismatch.pt`. On other compatible vLLM versions, use the performance
same-state check without `--audit-head`. Check `diagnostics.json` for capacities,
qualification and coverage. TP2 supports same-state native sampling checks
without that flag. The
[TP2 query shadow](research/TP2.md#same-state-query-shadow) adds route,
candidate and packet diagnostics. Compare unpadded exact M when testing
bitwise consistency with stock.

Recompare saved artifacts without GPU execution:

```bash
python3 scripts/verify_sequences.py --from-run runs/e2e_tp1
```

Use `scripts/trace_divergence.py --help` for token divergence tracing.
`divergence.json` includes comparisons to the source timed runs as well as
comparisons between the traced runs. `first_diffs.csv` has only a header when
all traced tokens match.
Separate verification and instrumented profiling from measured throughput.

## Model validation

See [MODELS.md](MODELS.md) for runtime eligibility and current validation status.
The following are test recipes; new model/GPU combinations need verification.

### Qwen MoE / medium-size MoE

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 CUDA_VISIBLE_DEVICES=0 python scripts/benchmark_speed.py --model /models/moe-checkpoint --out runs/moe_tp1 \
  --tp 1 --dtype half --assume-rn --batch-sizes 1 2 4 8 16 32 64 \
  --max-m 64 --max-model-len 1024 --waves 2 --stock-repeats 1 --speed-repeats 1

CUDA_VISIBLE_DEVICES=0 python scripts/verify_same_state.py \
  --from-run runs/moe_tp1 --out runs/moe_tp1_same_state --assume-rn
```

For TP2, use two GPUs, `--tp 2` and a different output directory. Ordinary
progressive TP2 benchmarks select `direct_fused_global` by default; use the
same settings for the separate same-state verification.

### Tied weights, BF16 and large M

Test a tied FP16 checkpoint (and then BF16 on the same checkpoint):

```bash
for DTYPE in half bfloat16; do
  VLLM_ENABLE_V1_MULTIPROCESSING=0 CUDA_VISIBLE_DEVICES=0 \
  python3 scripts/benchmark_speed.py --model Qwen/Qwen3-0.6B \
    --dtype "$DTYPE" --assume-rn --tp 1 --batch-sizes 1 2 4 8 16 \
    --max-model-len 1024 --output-len 128 --waves 1 \
    --out "runs/tied_${DTYPE}"
  CUDA_VISIBLE_DEVICES=0 python3 scripts/verify_same_state.py \
    --from-run "runs/tied_${DTYPE}" --out "runs/audit_tied_${DTYPE}" \
    --assume-rn --audit-head
done
```

Test large exact decode shapes independently of BF16/tied coverage:

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 CUDA_VISIBLE_DEVICES=0 \
python3 scripts/benchmark_speed.py --model JunHowie/Qwen3-8B-GPTQ-Int4 \
  --dtype half --assume-rn --tp 1 --max-m 64 --head-shapes 32 64 \
  --batch-sizes 32 64 --fixed-m --max-model-len 1024 \
  --output-len 128 --waves 1 --out runs/large_m_tp1
CUDA_VISIBLE_DEVICES=0 python3 scripts/verify_same_state.py \
  --from-run runs/large_m_tp1 --out runs/audit_large_m_tp1 \
  --assume-rn --audit-head
```

The fixed-output-length workload is deliberate: it isolates the requested
exact M. Staggered TP1 performance requests use larger qualified captures;
strict and speculative paths can bypass unlisted shapes. To test exact intermediate shapes,
include all M you want qualified and budget GPU memory accordingly. For TP2 FP16, use `--tp 2`, two visible GPUs and
omit `--audit-head` (the TP1-only detailed audit); same-state native sampling
verification is available without that flag.

### Gemma 4 / Qwen3.8 / Qwen4

For Gemma 4 TP1 BF16 on a 48 GiB GPU:

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 CUDA_VISIBLE_DEVICES=0 python scripts/benchmark_speed.py \
  --model InfiniCloud/gemma-4-26B-A4B-it-GPTQ-INT4-G64 \
  --dtype bfloat16 --tp 1 --batch-sizes 1 16 --max-m 16 \
  --head-shapes $(seq 1 16) --input-len 128 --output-len 128 \
  --waves 1 --warmup-output-len 64 --max-model-len 1024 \
  --stock-repeats 2 --speed-repeats 1 --assume-rn \
  --out runs/gemma4_tp1_bf16

CUDA_VISIBLE_DEVICES=0 python scripts/verify_same_state.py \
  --from-run runs/gemma4_tp1_bf16 --out runs/gemma4_tp1_bf16_same_state --assume-rn
```

For TP2 BF16, use the FP8-dynamic checkpoint (the G64 GPTQ checkpoint
has a stock Marlin TP2 loading limitation described in [MODELS.md](MODELS.md)):

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 CUDA_VISIBLE_DEVICES=0,1 python scripts/benchmark_speed.py \
  --model RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic \
  --linear-backend auto \
  --tp 2 --dtype bfloat16 --batch-sizes 1 16 --max-m 16 \
  --head-shapes $(seq 1 16) --progressive-base-bits 7 \
  --tp2-query-fallback --tp2-query-mode direct_fused_global \
  --input-len 128 --output-len 128 --waves 1 --max-model-len 1024 \
  --stock-repeats 1 --speed-repeats 1 --assume-rn \
  --out runs/gemma4_tp2_bf16

CUDA_VISIBLE_DEVICES=0,1 python scripts/verify_same_state.py \
  --from-run runs/gemma4_tp2_bf16 --assume-rn \
  --out runs/gemma4_tp2_bf16_same_state
```

For Qwen3.8/Qwen4, replace the model ID and choose its supported native dtype.
Begin with the default coarse INT5 path unless the
[coarse-setting pilot](research/TP1.md#coarse-screening-pilot) suggests
testing other options. Add `--trust-remote-code` if required for the
trusted checkpoint tokenizer. These model-specific commands require real
GPU validation. Check `fallback_summary.csv`, `accuracy.csv`, and startup logs
before extending concurrency.

## Diagnostics and profiling

Use `--tp-profile` on a separate run to measure GPU stage timings; the
instrumentation changes launch and scheduling overhead.
Use `scripts/summarize_tp1_profile.py` or `scripts/summarize_tp2_profile.py`
on the result directory. The [TP1](research/TP1.md) and [TP2](research/TP2.md)
research guides describe candidate, timing and memory diagnostics. The
ordinary benchmark should be run without timing instrumentation.

### TP2 startup diagnostics

Use this when the first run of a new Native shape is much slower than a
subsequent run. This is an opt-in diagnostic, not a performance optimization.
It does not insert GPU events into a Head CUDA Graph, enable stage-count
kernels, or change screening, rescore, threshold or sampling policy.

Create a fresh Native settings cache, then reuse it verbatim:

```bash
mkdir -p runs
BASE=$(mktemp -d runs/gemma4_tp2_startup_XXXXXX)
for phase in cold warm; do
  VLLM_ENABLE_V1_MULTIPROCESSING=0 CUDA_VISIBLE_DEVICES=0,1 python scripts/benchmark_speed.py \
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

## Demo

```bash
CUDA_VISIBLE_DEVICES=0 python3 scripts/demo_match.py \
  --model JunHowie/Qwen3-8B-GPTQ-Int4 --assume-rn --out runs/demo_tp1 --tp 1 --output-len 512
```

The default demo uses one prompt, one independent Stock run and one LightHead
run, normal vLLM, and clean streaming output. Worker logs are saved to files.
Generation time is a reference value including streaming overhead and excludes
startup and warmup. Use `--prompts prompts.json` to supply a JSON list of custom
prompt strings.

## Research tools

Standalone quantization, tuning and historical evaluation results
are documented in [TP1 research](research/TP1.md#legacy-research-tools),
[TP2 research](research/TP2.md) and [split INT8](SPLIT_INT8.md).
The [technical report](TECHNICAL_REPORT.md) and
[directed bounds proof](bounds_directed_proof.md) explain the underlying
numerical assumptions.

### Experimental fused restoration and sparse speculative union

The earlier two-digit Tensor Core residual prefilter was removed after
it increased Q128 refinement latency (486 to 848 us). The following
independent changes instead preserve the existing directed bounds
and reduce intermediate writes or vocabulary scanning:

* `--fused-restore` (`LIGHTHEAD_FUSED_RESTORE=1` for manual serving).
* `--spec-sparse-union` (default on; disable with `--no-spec-sparse-union` or `LIGHTHEAD_SPEC_SPARSE_UNION=0` for manual serving).

The fused restoration path requires the existing INT8 outward norm screen
with FP32 rechecking, three sign residual planes, sparse storage and
M>=16. It keeps the original rounding directions and seed handling, but
restores and refines candidates in one kernel instead of emitting an
intermediate restored list. Full audit, snapshots and stage-count traces
retain the original path. Dynamic requests that require more than the seed
set use the original dense initial-bound re-emission and refinement.

The sparse union path deduplicates the already validated seed/terminal lists
of selected rows with a vocabulary bitset, rather than reading a dense
mask across the vocabulary for each selected row. Group labels, padded
rows, malformed list checks and full-count overflow routing are preserved.
TP1/TP2 speculative primary and retry routes share this helper; the
ordinary TP1 sparse union remains unchanged.

The fused FP32 reduction tree can differ from the old tiled restoration:
outward rounding still encloses the true residual dot and cutoff ties are
retained. This is a bound-preserving transformation, not a claim of
bitwise-identical intermediate endpoints or of improved measured throughput.

GPU regression tests:

```bash
python -m unittest -v lighthead.native.lt_backend.test_cuda_fused_restore \
  lighthead.bounds.screening.test_cuda_sparse_union
```

Fused restoration remains opt-in. Sparse speculative union is enabled by default after the Q128 diagnostic reduced Native union from 46.0 to 22.4 us with no observed sampled token mismatches. This is a substage result, not a throughput claim. For a TP1 EAGLE3 comparison use the same
model, draft checkpoint and workload in every profile. These profiles
are diagnostic-only (they run paired Native sampling); do not use their
throughput as serving benchmark data.

```bash
for mode in base restore union both; do
  extra=()
  if [ "$mode" = restore ] || [ "$mode" = both ]; then extra+=(--fused-restore); fi
  if [ "$mode" = base ] || [ "$mode" = restore ]; then extra+=(--no-spec-sparse-union); fi
  python scripts/benchmark_serving.py \
    --model InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 \
    --draft-model BLR2/Eagle3-Qwen3.5-9B \
    --devices 0 --tp 1 --dtype half --platform L40S \
    --spec-timing --concurrency 32 --num-prompts 256 --output-len 256 \
    --out "runs/fusion_profile_${mode}" "${extra[@]}"
done
```

Compare `initial_bounds_us + refine_us` (not refinement alone, because
the fused kernel moves the FP32 restoration across the timing boundary),
`native_union_us`, `screen_us`, and `graph_us` in `profile.log`.
Read `fused_restore_active` and `spec_sparse_union_active` to confirm
the requested experimental paths were actually used. Keep the original
route if an ablation is slower or qualification fails. Confirm same-state
matching with `--spec-shadow` separately before timed serving comparisons.
For ordinary verification, `verify_same_state.py --fused-restore` enables
the restoration ablation; use the normal workload arguments.
