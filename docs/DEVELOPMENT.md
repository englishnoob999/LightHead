# LightHead development evaluation

Ordinary `vllm serve` does not require these scripts. The combined benchmark
uses the public plugin and a developer-only reference mode with the same
PyTorch sampler and precision contract, but the original FP16 Head. Batch
Invariance, hidden-state tracing, per-token reference audits and streaming are
not used in the timed benchmark. Model loading, qualification, graph capture,
warmup, diagnostic RPCs and artifact serialization are outside timed generation.

## Container (optional)

Docker Compose 2.30 or newer and NVIDIA Container Toolkit are required.
The single container exposes all GPUs and installs LightHead on startup.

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

## Reference settings

Each evaluation command is independent of the serving Quick Start. Install the
package in the matching GPU environment and pass `--assume-rn` (or explicitly
export `LIGHTHEAD_ACCEPT_RN_ASSUMPTIONS=1`). No previous shell exports are
required. The worker clears inherited LightHead and Batch Invariance overrides
and applies the following settings before importing vLLM:

- `VLLM_PLUGINS=lighthead`, `LIGHTHEAD_ENABLED=1`, `LIGHTHEAD_ACCEPT_RN_ASSUMPTIONS=1`, `VLLM_USE_FLASHINFER_SAMPLER=0`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `VLLM_MARLIN_USE_ATOMIC_ADD=0`, `VLLM_WORKER_MULTIPROC_METHOD=spawn`.
- FP16, PP1, Marlin by default (`--linear-backend marlin`), native PyTorch sampling, synchronous scheduling (`--no-async-scheduling`), prefix caching (`--disable-prefix-caching`) and batch-sharded sampling (`--disable-batch-sharded-sampling`) disabled, FlashInfer autotune disabled, `generation_config=vllm`, FULL_DECODE_ONLY CUDA graphs. Batch Invariance is disabled.
- GPU memory utilization 0.60, KV cache 4 GiB, per-engine max sequences and capture sizes determined by requested C; temperature 0.6, top-k 20, top-p 0.95, seed capacity 32 and explicit request seeds. Context length, input/output length, repeats and waves are controlled by CLI arguments.
- Model IDs are resolved once by the controller to a standard Hugging Face cache snapshot before offline workers start. Local checkpoint paths also work. Missing model files are downloaded if needed; `HF_HUB_OFFLINE=1` or `LIGHTHEAD_HF_LOCAL_ONLY=1` requires a complete cached snapshot. `MODEL_REVISION` optionally selects a revision (default `main`). Runtime weight-statistics `.pt` assets and Native startup records are created automatically under `LIGHTHEAD_CACHE_DIR` (default `~/.cache/lighthead` or `$XDG_CACHE_HOME/lighthead`). No manual asset preparation or prior run is required for the public evaluation scripts.

These settings apply to both Stock and LightHead in Benchmark and Demo, and to
the Native reference in Same-state verification. The normal serving path does
not inherit the experimental reproducibility-only settings.

## Combined E2E benchmark

```bash
CUDA_VISIBLE_DEVICES=0 python3 scripts/benchmark_speed.py \
  --model JunHowie/Qwen3-8B-GPTQ-Int4 --assume-rn --out runs/e2e_tp1 --tp 1 \
  --batch-sizes 1 2 4 8 16 --max-model-len 1024 --waves 4 --output-len 512

CUDA_VISIBLE_DEVICES=0,1 python3 scripts/benchmark_speed.py \
  --model JunHowie/Qwen3-8B-GPTQ-Int4 --assume-rn --out runs/e2e_tp2 --tp 2 \
  --batch-sizes 1 2 4 8 16 --max-model-len 1024 --waves 4 --output-len 512

cat runs/e2e_tp1/summary.csv
cat runs/e2e_tp2/summary.csv
```

By default one Stock engine and one LightHead engine are started per TP setting
and reused across all C values. Each case has its own warmup and counter reset.
`--per-c-engine` restores separate engines for controlled comparisons, which
also restores the earlier per-C engine capacity and TP2 capacity policy.
`--stock-repeats 2` checks observed Stock repeatability. The default workload is
staggered-length offline generation, not a continuous-arrival HTTP load test.
Use `--fixed-m` for equal output budgets. Each output directory must be new.

The generated token IDs and decoded texts from the timed generation are saved
and compared without running the model again. `summary.csv` combines throughput,
relative gain, positional token agreement, exact sequence/text agreement, and
fast-path coverage status. The detailed `speed.csv`, `accuracy.csv`, `status.csv`,
`token_comparison.json`, per-case diagnostics and engine logs remain available.
The baseline is the first Stock repeat for each C. An E2E mismatch does not
invalidate measured throughput or prove a Head error. `--require-match` makes
an observed mismatch or incomplete fast-path coverage exit with code 2; without
it, a successfully measured run exits 0 and records the comparison status.
The final table and `summary.csv` report `MATCH` or `UNMATCH` for each LightHead
repeat against Stock run 1, based on token IDs and decoded text. The aggregate
diagnostic status remains in `status.csv` and `summary.csv` (`diagnostic_status`),
including `MATCH_NO_STOCK_REPEAT` (observed equality without baseline repeats),
`STOCK_NONDETERMINISTIC`, and `INCOMPLETE`. Strict exit checks are unchanged.

### Controlled Qrita comparison (TP1)

Add `--compare-qrita` to the combined benchmark and set
`VLLM_ENABLE_V1_MULTIPROCESSING=0` for all three arms. The Qrita arm runs in its
own process with `VLLM_PLUGINS=''` and `LIGHTHEAD_ENABLED=0`. It shares the
same workload, engine sizes, precision flags, Marlin configuration, CUDA graph
mode and sampling parameters as the other arms; FlashInfer is disabled in all
three to isolate the Qrita comparison. This is not an unrestricted default-vLLM
or online serving measurement. Active top-k and top-p are required.

The Qrita baseline uses the original vLLM Triton top-k/top-p dispatch. A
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

The current README reports the three-arm benchmark, with three timed
runs per configuration (arithmetic mean throughput). The Qrita-enabled arm
uses the standard Qrita sampler for this controlled profile, not unrestricted
default serving settings. The equality reference is vLLM w/o Qrita.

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


The earlier private-workspace README table reported a TP1 speed-mode experiment with
`VLLM_ENABLE_V1_MULTIPROCESSING=0` and Batch Invariance disabled. The fast
cuBLASLt path and dynamic capacity selection are retained. The reported
command used the same core workload settings, with three requested Vanilla and
LightHead repeats. All displayed LightHead runs matched Vanilla run 1.

| C | Repeat | Vanilla tok/s | LightHead tok/s | Gain | Token agreement | Exact texts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 123.57 | 141.35 | +14.38% | 100.00% | 4/4 |
| 1 | 2 | 123.57 | 141.56 | +14.55% | 100.00% | 4/4 |
| 1 | 3 | 123.57 | 141.28 | +14.33% | 100.00% | 4/4 |
| 2 | 1 | 181.14 | 210.46 | +16.18% | 100.00% | 8/8 |
| 2 | 2 | 181.14 | 210.94 | +16.45% | 100.00% | 8/8 |
| 2 | 3 | 181.14 | 210.59 | +16.25% | 100.00% | 8/8 |
| 4 | 1 | 296.02 | 345.80 | +16.82% | 100.00% | 16/16 |
| 4 | 2 | 296.02 | 346.40 | +17.02% | 100.00% | 16/16 |
| 4 | 3 | 296.02 | 345.82 | +16.82% | 100.00% | 16/16 |
| 8 | 1 | 520.71 | 608.87 | +16.93% | 100.00% | 32/32 |
| 8 | 2 | 520.71 | 609.98 | +17.14% | 100.00% | 32/32 |
| 8 | 3 | 520.71 | 609.16 | +16.99% | 100.00% | 32/32 |
| 16 | 1 | 935.26 | 1094.54 | +17.03% | 100.00% | 64/64 |
| 16 | 2 | 935.26 | 1095.20 | +17.10% | 100.00% | 64/64 |
| 16 | 3 | 935.26 | 1093.77 | +16.95% | 100.00% | 64/64 |

All 15 displayed comparisons matched, totaling 372/372 exact sequences
(counting repeated workloads). The earlier README throughput was the arithmetic mean of
three displayed LightHead rates per C, with gain computed from the mean and
first Vanilla rate; rounding can differ slightly from the displayed per-run
gains. The maximum individual reported gain is +17.14%. The supplied table
does not show the separate Vanilla repeat comparisons, full manifests, or logs.
This is observed E2E agreement, not a universal determinism guarantee.

### Default shared-workspace TP1 results

Three timed repeats per C under the same dynamic reference settings as above,
using shared workspace. The previous README reported the mean shared rates.
All 372/372 sequences matched the first Vanilla run; the private comparison
also matched 372/372 sequences. These E2E results are separate from the earlier
private-workspace same-state audit.

| C | Shared Vanilla tok/s | Shared LightHead tok/s (three repeats) | Private LightHead tok/s (three repeats) |
|---:|---:|---|---|
| 1 | 123.55 | 141.08, 141.17, 141.27 | 141.30, 141.49, 141.18 |
| 2 | 181.23 | 210.25, 210.24, 210.27 | 210.47, 210.70, 210.35 |
| 4 | 295.84 | 346.12, 345.73, 345.65 | 345.65, 346.21, 345.76 |
| 8 | 517.92 | 609.20, 608.82, 608.72 | 609.10, 609.52, 608.99 |
| 16 | 930.82 | 1094.88, 1094.28, 1094.06 | 1095.29, 1094.96, 1094.71 |

The reported rates are rounded terminal outputs, not raw CSV values.

A separate fixed-M test (C=1,2,4,8,16,32,64; 128 output tokens, two waves,
max M=64) matched all 32,512 token positions in each workspace mode.
Additional allocated bytes: 3,671,598,080 private vs 3,408,617,984 shared;
additional reserved bytes: 10,653,532,160 vs 9,181,331,456. These are allocator
measurements for the initialized engine, not measured KV cache savings.

### Earlier experiments with multiprocessing enabled

The previous README table reported single-run speed-mode measurements and
separate same-state verification of their saved workload. The independently
generated token/text results from those timed runs were:

| C | Token agreement | Exact texts |
|---:|---:|---:|
| 1 | 100.00% | 4/4 |
| 2 | 100.00% | 8/8 |
| 4 | 100.00% | 16/16 |
| 8 | 98.44% | 30/32 |
| 16 | 100.00% | 64/64 |

A subsequent reported five-repeat speed-mode measurement yielded the following
results. Each row compares against the same first Vanilla baseline for its C.
These measurements are separate from the earlier single-run speed results;
they are not additional same-state verification runs.

| C | Repeat | Vanilla tok/s | LightHead tok/s | Gain | Token agreement | Exact texts |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 | 517.41 | 593.74 | +14.75% | 96.72% | 31/32 |
| 8 | 2 | 517.41 | 592.17 | +14.45% | 99.67% | 31/32 |
| 8 | 3 | 517.41 | 592.87 | +14.58% | 100.00% | 32/32 |
| 8 | 4 | 517.41 | 593.45 | +14.69% | 100.00% | 32/32 |
| 8 | 5 | 517.41 | 591.68 | +14.35% | 100.00% | 32/32 |
| 16 | 1 | 934.17 | 1070.43 | +14.59% | 96.82% | 59/64 |
| 16 | 2 | 934.17 | 1068.45 | +14.37% | 98.01% | 61/64 |
| 16 | 3 | 934.17 | 1069.92 | +14.53% | 98.01% | 61/64 |
| 16 | 4 | 934.17 | 1070.91 | +14.64% | 98.01% | 61/64 |
| 16 | 5 | 934.17 | 1068.15 | +14.34% | 97.89% | 62/64 |

Mean reported gain: +14.56% (C=8), +14.49% (C=16). Exact text agreement
across the five repeats: 158/160 (98.75%) and 304/320 (95.00%), respectively.
These comparisons share a baseline and are not independent statistical trials.
The supplied repeat table does not establish Vanilla-to-Vanilla repeatability
or the cause of any first divergence. Full run manifests and logs were not
provided with these reported results.

The separate speed-mode same-state run with `--audit-head` reported:

| C | Matched/checked tokens | Fast tokens | Exact sequences | Audit |
|---:|---:|---:|---:|---|
| 1 | 2048/2048 | 2041 | 4/4 | PASS |
| 2 | 3072/3072 | 3058 | 8/8 | PASS |
| 4 | 5120/5120 | 5083 | 16/16 | PASS |
| 8 | 9216/9216 | 9111 | 32/32 | PASS |
| 16 | 17408/17408 | 17204 | 64/64 | PASS |
| Total | 36864/36864 | 36497 | 124/124 | PASS |

This is observed same-input numerical and sampling evidence, not a guarantee
of independent E2E text equality. The two evaluations address different properties.

### Benchmark and detailed audit

The benchmark uses the qualified cuBLASLt backend with dynamic candidate capacity.
Use `--fixed-m` and `--per-c-engine` for fixed-length or isolated-engine tests,
`--vanilla-repeats` for baseline repeatability and `--require-match` for a strict
exit status. The default benchmark reports throughput and observed E2E equality
without requiring E2E equality for a successful timing run.

`--audit-head` on `verify_same_state.py` runs an untimed TP1 audit of bounds,
seed values, containment, retained FP16 bits, filtered logits and token/route
checks on attempted steps. It aborts on discrepancy and writes `mismatch.pt`.
Check `diagnostics.json` for selected capacities, qualification and coverage.

Recompare saved artifacts without GPU execution:

```bash
python3 scripts/verify_sequences.py --from-run runs/e2e_tp1
```

## Separate correctness diagnostics

`verify_same_state.py` checks the original Native Head and LightHead on identical
live hidden states and sampling inputs. This is a diagnostic, not a throughput
measurement or an unconditional proof. `trace_divergence.py` investigates first divergences; the combined benchmark already checks independent E2E agreement.

```bash
CUDA_VISIBLE_DEVICES=0 python3 scripts/verify_same_state.py \
  --model JunHowie/Qwen3-8B-GPTQ-Int4 --assume-rn --out runs/same_state_tp1 \
  --tp 1 --batch-sizes 16 --max-model-len 1024 --waves 4 --output-len 512
```

## English streaming demo

```bash
CUDA_VISIBLE_DEVICES=0 python3 scripts/demo_match.py \
  --model JunHowie/Qwen3-8B-GPTQ-Int4 --assume-rn --out runs/demo_tp1 --tp 1 --output-len 512
```

The default demo uses one prompt, one independent Stock run and one LightHead
run, normal vLLM, and clean streaming output. Worker logs are saved to files.
Generation time is a reference value including streaming overhead and excludes
startup and warmup. Use `--prompts prompts.json` to supply a JSON list of custom
prompt strings.

## Historical research audit

`lighthead evaluate` supports independent quantization ablations:

```bash
lighthead evaluate MODEL runs/int3-l4 --target head --method lighthead stock \
  --assume-rn --base-bits 3 --quant-objective l4 --no-activation-weighting
```

- `--base-bits {3,4,5,6,7}` selects the base bit width. `--residual-stages {2,3}` selects the number of 1-bit refinements.
- `--quant-objective {l2,l3,l4,maxabs}` selects the base-scale fitting objective. `--no-activation-weighting` uses a uniform fitting proxy in place of RMSNorm weights. `--no-diagonal-scaling` uses the identity diagonal in the screening bound.
- Runtime screening uses L2. For initial-bound diagnostics, `lighthead ablation joint` accepts `--holder-steps 32 --holder-residual-norms 2 3 4` and reports alternatives with dual activation norms alongside the L2 baseline.

`lighthead evaluate`, `lighthead benchmark`, `lighthead trace`, `lighthead tune`,
`lighthead dispatch`, and `scripts/evaluate.sh` retain the original native and
per-step audit/accuracy and dispatch/tuning pipeline. Their strict evidence
gates are unchanged; they are not called by the public startup. The old
`configure`, `export-plugin`, and `serve` commands remain for reproducing
legacy audited profiles. Those commands are no longer the default deployment
procedure. The old E2E audit checks candidate bounds and same-input FP16/sampler
agreement, whereas the combined benchmark compares generated sequences across runs. They address different properties.

```bash
bash scripts/evaluate.sh JunHowie/Qwen3-8B-GPTQ-Int4 runs/research_audit \
  --tp 1 --target e2e --metric all --method stock lighthead \
  --dynamic-m --batch-sizes 1 2 4 8 16 --assume-rn
```

Persistent Native/E2E evidence must be regenerated when the source fingerprint changes; existing compatible model assets can be reused. Public startup stores a separate Native cache and does not
publish fake E2E audit results.


### Explicit shared-workspace A/B test

Install the package, use the same GPU and model cache, and compare the two
workspace modes with identical workloads and captured shapes. For example:

```bash
for WORKSPACE in private shared; do
  VLLM_ENABLE_V1_MULTIPROCESSING=0 CUDA_VISIBLE_DEVICES=0 \
  python3 scripts/benchmark_speed.py \
    --model JunHowie/Qwen3-8B-GPTQ-Int4 --assume-rn --tp 1 \
    --workspace "$WORKSPACE" --max-m 64 \
    --batch-sizes 1 2 4 8 16 32 64 --fixed-m \
    --max-model-len 1024 --input-len 128 --output-len 128 --waves 2 \
    --out "runs/workspace_${WORKSPACE}"
done
```

Compare `summary.csv` for throughput, E2E agreement and additional allocator
bytes. With a reused engine, the memory figures describe the same initialized
engine for every C, not a per-C allocation. Per-rank details are in each
case's `startup.json` and `result.json`. For a new backend or changes to scratch lifetimes, validate within-run M
changes using a staggered M<=16 workload and `verify_same_state.py --audit-head`. Do not interpret fixed-length tests alone
as proof that the scratch is safe across shape changes. For TP2, use two
GPUs and omit the TP1-only `--audit-head` flag.
