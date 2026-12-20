# LightHead — use the regular vLLM server

The normal serving path no longer runs a Stock/Audit/Speed workload, captures
prompts, searches dispatch configurations, or requires an E2E audit profile.
The vLLM plugin registers through `vllm.general_plugins`; the worker determines
TP and available batch sizes from the loaded runner. The serving paths reuse the existing
Humming Native INT5 / progressive residual / FP16 recomputation implementation.
No vLLM source files are patched on disk. This remains an experimental adapter to
private V2 runner APIs originally qualified in vLLM 0.34.0, not a generic version-independent plugin.
Ordinary performance mode checks the actual runner API instead of requiring an exact version string. Ordinary performance mode does not require a model-family, architecture, class-name or checkpoint tensor-name allowlist. It uses the actual loaded floating head, checks geometry and the projection, and uses uniform channel-ranking weights if no compatible final norm exists. Strict, legacy audit, and speculative paths retain the version requirement. A compatible loaded head and actual projection probes are still required. Ordinary stock benchmarks configure the same native PyTorch sampler without installing the Head/runner hook; profiling and traced runs retain full instrumentation.

## Installation and serving

Install into an existing matching vLLM/PyTorch/CUDA/Triton/Humming environment.
CUDA headers, a C++ compiler and conditional CUDA graph support are required.

```bash
pip install --no-deps -e .
export USE_LIGHTHEAD=1
vllm serve JunHowie/Qwen3-8B-GPTQ-Int4 --max-num-seqs 16
```

For TP2 expose two matching GPUs (`CUDA_VISIBLE_DEVICES=0,1`) and add
`--tensor-parallel-size 2`. Hugging Face model IDs use the standard model cache;
local checkpoint paths also work. No manual assets or benchmark profiles are needed. Use vLLM's default dtype and linear backend unless the checkpoint needs a specific override. Remote checkpoint Python code still requires explicit `--trust-remote-code`.

For a fixed-M text benchmark the equivalent minimal invocation is:

```bash
python scripts/benchmark_speed.py --model MODEL_ID --tp 2 \
  --batch-sizes 1 16 --fixed-m --output-len 128 --out runs/test
```

INT5 / three residual refinements, native checkpoint FP16/BF16 dtype, automatic linear backend, one measured wave and one repeat per arm are defaults. With `--fixed-m`, only the requested M shapes are captured unless `--head-shapes` is specified. `--max-m` defaults to the largest requested concurrency and context length defaults to at least 1024, adjusted for the workload. The optimized TP2 query-local route defaults to `direct_fused_global` for fixed-request diagnostics/benchmarks and `direct_fused` for live serving. Explicit `--no-tp2-query-fallback`, `--tp2-query-mode legacy`, and the split-INT8 options preserve historical ablations. The old boolean-only `--tp2-query-fallback` selects the legacy query route; omit both query options for the optimized default. The benchmark accepts the RN assumptions by default in performance mode; strict still requires explicit acceptance.
`USE_LIGHTHEAD=1` enables the plugin and accepts the arithmetic assumptions
behind candidate screening. If you already set `VLLM_PLUGINS`, include `lighthead`
in that list. Existing `LIGHTHEAD_ENABLED` and `LIGHTHEAD_ACCEPT_RN_ASSUMPTIONS`
settings still work when `USE_LIGHTHEAD` is unset.

### Serving compatibility, not a reproducibility profile

Ordinary serving does not globally change vLLM's sampler selection (Qrita or FlashInfer),
scheduler, prefix caching, or batch sharding. For BF16 performance serving only, the worker disables PyTorch reduced-precision BF16 matmul reduction to meet the arithmetic assumptions; this may also affect model-body matmuls. Set `LIGHTHEAD_PRESERVE_MATMUL_PRECISION=1` to keep the existing worker setting (incompatible BF16 paths then use stock). Other global PyTorch precision flags remain unchanged.
Eligible decode batches use LightHead's compact sampler. TP1 handles failed
candidate or sampler certificates with a full FP16 projection and local native
PyTorch sampling inside the same CUDA graph, with no host predicate read.
Unsupported batches use the original runner and its sampler. TP2 retains its
existing collective route decision and original-runner fallback. None of these
choices changes global sampler settings. Identical seeded draws to every other
sampler implementation are not promised. Benchmark/demo/verification use an
isolated reproducibility profile instead.

Top-k, top-p and temperature are read per request, including mixed values in a
batch, greedy decoding and vLLM-generated seeds. The graph is not specialized to
request values. Finite positive top-k is accelerated when the required support
fits a qualified candidate capacity. Stochastic sampling without a finite top-k
requires full-vocabulary support under the current certificate and uses the
original runner. Extreme temperatures, unsupported logits processing and
missing shapes also bypass LightHead. Serving selects the LM-head shape from
the rows vLLM gathers for sampling, including mixed prefill/decode steps.
vLLM still suppresses output for unfinished prefill chunks and computes prompt
logprobs separately. Async scheduling and prefix caching remain available.
With batch-sharded sampling enabled, eligible TP2 steps replace the entire
sample call with a compact candidate gather and return full-batch token IDs on
both ranks. Other steps retain the original batch-sharded sampler and all-to-all.
The adapter does not implement vLLM's batch sharder inside LightHead itself.

```bash
curl -sS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"JunHowie/Qwen3-8B-GPTQ-Int4","prompt":"Explain GPU memory bandwidth.","max_tokens":128,"temperature":0.8,"top_k":40,"top_p":0.9}'
```

Look for `[LightHead] TP1 ready M=...` or `[LightHead] TP2 rank=... ready M=...`.
TP1 dynamic serving keeps fallback on the GPU. When the candidate set passes
qualification but the compact top-p cutoff is inconclusive, the single-capacity
path tries the native filter with the retained logits before recomputing the
full head. TP2 retains the existing single collective route
readback because the distributed fallback cannot be put inside a rank-local
CUDA conditional node. GPU correctness and throughput of dynamic serving,
including async scheduling, prefix caching and batch sharding together, remain
unvalidated; published measurements use the reference evaluation profile.
A GPU-only sampler smoke test (mixed parameters and forced fallback) is
available as `python -m lighthead.sampling.dynamic_gpu_smoke`.

## Speculative decoding (experimental)

Use vLLM's regular `--speculative-config` option. With standard rejection
sampling, LightHead can accelerate the target LM head for an all-greedy
verification batch (`temperature: 0`) that has no logits processing, grammar
mask, or requested logprobs. The head certificate preserves all maximum-logit
ties. On TP1 the target passes winner IDs directly to greedy verification and
uses vLLM's sampled/rejected bookkeeping. Other batches use the original target
projection. `LIGHTHEAD_BATCH_SIZES` counts **logits rows** for target verification,
including rows from prefill requests in the same step. For example, two requests
with four drafts each need an M=10 path. Eligible greedy steps before the first
draft is available can also use the target path.

Set `LIGHTHEAD_ROW_FALLBACK=1` to retain certified token IDs per row on the TP1
greedy target. If a shared candidate set exceeds capacity, LightHead tries up
to two smaller sets at the original GEMM shape. If any row still needs the full
head, LightHead runs the original GEMM and reduces its logits for those rows.
The accuracy benchmark sets this option to `0`.

Set `LIGHTHEAD_SPEC_DRAFT=1` to qualify the greedy draft LM head from its own
weights on TP1. The draft path counts one row per proposal request. It supports
standalone `draft_model` checkpoints with the reviewed model/head layouts and
the vLLM 0.34 native `Eagle3LlamaForCausalLM` implementation. The EAGLE-3
path selects the best certified candidate directly in the target vocabulary,
including ties in target-token order. A failed certificate calls the original
EAGLE-3 projection and greedy sampler. Probabilistic drafts, local argmax
reduction, acceptance estimation, and unsupported layouts use the vLLM path.

Select PIECEWISE CUDA graphs to run the draft sampler outside vLLM's full
draft graph while keeping LightHead's own head graphs. `--enforce-eager` is
also available for a smoke test. With full vLLM draft graph replay, vLLM runs
the original draft projection inside its graph.

For TP=2 or higher, use `--dtype half --tensor-parallel-size N` with a target
and draft combination that vLLM supports at the chosen TP size. LightHead
accelerates the greedy target head with standard rejection sampling, fixed
draft allocation, and vLLM's default unsharded sampler. Each rank sends its
best certified token per logits row. Physical vocabulary padding is excluded
from the candidates. If any shard fails the certificate, all ranks use the
original projection. Successful steps verify the exchanged token IDs directly.
The draft head uses vLLM. Look for
`[LightHead] TP<N> speculative target accelerated` on the first successful live
step. `LIGHTHEAD_BATCH_SIZES` still counts target logits rows. The standard
LightHead sampling path for serving without speculation supports TP1 and TP2.

To try larger TP speculative target shapes, set `LIGHTHEAD_MAX_M=512` and
optionally `LIGHTHEAD_BATCH_SIZES=128,256,512`. Each seed GEMM retains the original
`M` with at most 4096 gathered weight rows. The larger shapes require both the
Native descriptor checks and directed intervals that certify the selected FP16
logits. Candidate overflow or an inconclusive interval uses stock. The default
remains capped at 128, and the larger shapes need additional graph workspace.

```bash
export CUDA_VISIBLE_DEVICES=0
export USE_LIGHTHEAD=1
export LIGHTHEAD_SPEC_DRAFT=1

vllm serve Qwen/Qwen3-8B --dtype half --tensor-parallel-size 1 \
  --max-model-len 2048 --max-num-seqs 1 \
  --compilation-config '{"cudagraph_mode":"PIECEWISE"}' \
  --speculative-config '{"method":"eagle3","model":"RedHatAI/Qwen3-8B-speculator.eagle3","num_speculative_tokens":3,"draft_sample_method":"greedy","rejection_sample_method":"standard"}'
```

The example sets vLLM's context limit to 2048 tokens. Adjust `--max-model-len`
for your workload.

For GPU validation, compare generated token IDs and vLLM draft acceptance
metrics for the same prompts with LightHead off, with its target path enabled,
and with both paths enabled. Keep the vLLM graph mode fixed for that comparison.
Use `temperature: 0` and `chat_template_kwargs: {"enable_thinking": false}`
with this checkpoint. The `[LightHead] TP1 speculative draft replay` log confirms
that a live proposal reached LightHead. A replay may still use the full
projection when the certificate fails. End-to-end GPU agreement and throughput
for the EAGLE-3 draft adapter have yet to be measured.

## Runtime settings

| Environment variable | Default | Purpose |
|---|---|---|
| `USE_LIGHTHEAD` | unset | Set `1` to enable LightHead and accept its arithmetic assumptions |
| `VLLM_PLUGINS` | unset | Include `lighthead` if using a vLLM plugin allowlist |
| `LIGHTHEAD_SPEC_DRAFT` | unset | Opt in to supported TP1 greedy draft LM heads |
| `LIGHTHEAD_ROW_FALLBACK` | `0` | Opt in to row-level fallback for the TP1 greedy target |
| `LIGHTHEAD_MODE` | `performance` | TP1 ordinary decode: pad missing M to a qualified capture. `strict`: exact-M only; TP>=2 and speculative serving use stock in strict mode. |
| `LIGHTHEAD_MAX_M` | 16 for ordinary serving; automatic up to 128 for speculative serving | Maximum captured M. Ordinary serving supports up to 64. TP speculative target supports explicit opt-in up to 512 |
| `LIGHTHEAD_BATCH_SIZES` | automatic | Comma-separated captured shapes. Ordinary performance and strict use the same memory-conscious default: 1..16 plus 32, 64 and the configured maximum within the engine limit. Extra captures are opt-in. Speculative serving uses vLLM's decode widths |
| `LIGHTHEAD_EXPERIMENTAL_BF16` | 1 in ordinary performance mode | Set 0 to disable experimental BF16 head support; strict still requires opt-in |
| `LIGHTHEAD_PRESERVE_MATMUL_PRECISION` | 0 | Set 1 to preserve existing BF16 reduction precision and bypass incompatible Head paths |
| `LIGHTHEAD_PROGRESSIVE_BASE_BITS` | 5 | Coarse quantization width |
| `LIGHTHEAD_PROGRESSIVE_REFINEMENTS` | 3 | Number of residual stages |
| `LIGHTHEAD_TP2_QUERY_FALLBACK` | automatic | Enable query-local fallback for ordinary progressive TP2; set 0 for original batch fallback |
| `LIGHTHEAD_TP2_QUERY_MODE` | `direct_fused` (live serving) | Explicitly choose an experimental query route; legacy boolean-only opt-in retains legacy mode |
| `LIGHTHEAD_SHARE_WORKSPACE` | automatic (TP1 Lt: 1; TP2: 0) | Set 0 for private scratch or 1 for shared scratch |
| `LIGHTHEAD_SEED_COUNT` | 32 | Initial certified seed geometry (not a request top-k limit) |
| `LIGHTHEAD_CACHE_DIR` | `$XDG_CACHE_HOME/lighthead` or `~/.cache/lighthead` | Trusted local weight-statistics and Native startup cache |

Disable by setting `USE_LIGHTHEAD=0` or excluding `lighthead` from
`VLLM_PLUGINS`, then restart the server.
The ordinary TP2 compact sampler requires matching GPU/sampler contracts and
exactly two world ranks.
Unexpected CUDA/compilation failures stop rather than continuing in a possibly
corrupted CUDA context. See [evaluation](DEVELOPMENT.md#reference-settings) for
all settings used to reproduce measured results.

## Startup and caching

The worker reads the real loaded 16-bit head and final norm, builds/reuses the
weight-only channel statistics (`assets/<key>.pt` under the runtime cache), constructs the quantized Humming payload and
residual bounds, and performs Native shape qualification (seed and final
capacity only). Each exact M gets its own graph with a forced fallback check.
On cache hit the opaque cuBLASLt descriptor is imported only on matching library
version, checked with AlgoCheck, and freshly bit-compared. A recoverable
qualification miss triggers isolated requalification or disables that shape. Native discovery and torch.profiler run in a separate process, never in the serving worker.
No full generation, tokenizer/prompt capture, dispatch search, or per-token
reference audit is performed as a prerequisite to serving. The cache is separate
from legacy E2E audit evidence. Do not copy opaque cache records from untrusted
sources. Joint quantization/payload construction and graph capture still happen
at startup; these are not yet fully persisted as a ready-to-load GPU payload.
The C++ wrapper may also be compiled at startup. The ordinary serving path
runs no per-step diagnostic JSON writes. Humming autotune and dispatch search
are research-only in this revision; fixed per-M capacity hints are used.

Initial TP1 candidate hints: M=1: 192; M=2: 256; M=3..6: 384; M=7..8:
512; M=9..16: 1024; M=17..32: 2048; M=33..64: 4096. TP2 defaults to the reference capacity policy (256 for a one-request engine, 1024 for larger engines); the adaptive 256/512/1024 policy is optional.
Hints may be raised to meet seed geometry. Actual availability is qualified,
not assumed. Exact M is never padded for native projection. Ordinary TP2 capacity remains limited to 2048.

## Limitations and numerical contract

The runtime does not waive the directed bounds, candidate inclusion, sampler
certificate, Native FP16 eligibility checks, or fallback guards. However, the
previous persistent E2E audit gate is no longer a serving prerequisite. Native
qualification is finite empirical evidence, not a proof that every input will
match every GPU implementation. RN/accumulation assumptions remain conditional.
The combined benchmark observes cross-run agreement; identical
results on a finite sample do not prove unconditional sequence identity.
Ordinary performance mode accepts previously unseen model families if their loaded Head satisfies the same geometry, projection, sampler and arithmetic contracts. This is not universal model support; GPU validation is still necessary. Strict/speculative paths retain reviewed-family restrictions. Tied embeddings, BF16 and M>16 are experimental coverage outside the original published FP16 benchmark. TP>2 is experimental and supports
the greedy speculative target path. Explicit scratch sharing defaults to on for
TP1 Lt and is opt-in for multi-GPU paths.
The dynamic serving path leaves scheduling and caching options intact; their
interaction with the adapter requires hardware validation.

For independent benchmarks and historical per-step audit, see
[DEVELOPMENT.md](DEVELOPMENT.md). No developer script is required to start the
ordinary server.


## Experimental head coverage

### Tied embeddings

A tied checkpoint may contain `model.embed_tokens.weight` without a separate
`lm_head.weight`. Performance preflight leaves alias resolution to vLLM and qualifies the actual loaded head. Strict mode retains the check that the loaded head and token embeddings alias the same contiguous weight (matching pointer, dtype, shape, stride and device). The original shared
parameter is read-only, and no separate FP16/BF16 checkpoint weight is created.
The same quantization, projection and sampler eligibility checks still apply.
Unsupported Head/projection layouts bypass acceleration. TP1 and FP16 TP2 have
implementation paths; both require GPU validation for tied weights.

### Experimental BF16 (TP1 and TP2 query fallback)

Use `--dtype bfloat16` on the benchmark. The worker opts in automatically and
uses the same BF16 dtype in both engines. The cuBLASLt plans, actual tensor
hash, Humming base scale dtype, selective recomputation, output rounding
intervals, bitwise qualification and fallback all use BF16 rather than casting
the original head to FP16. Residual sign planes retain FP16 scales, and their
metadata is built against the actual decoded values with outward rounding.

The experimental arithmetic domain restricts nonzero original weights and
hidden inputs to absolute values in [2^-45, 2^8], D <= 65536, and stochastic
temperature to [2^-20, 2^20]. Zeros are allowed. Unsupported weights disable
the head; out-of-domain hidden states trigger full native fallback. BF16
inverse-cell radius uses |c|*2^-7 + 2^-126; metadata additionally bounds FP64
subtraction rounding. Native RN/FP32 accumulation and the Humming operand
contract remain assumptions. This is an experimental extension of the FP16
proof, not an independently validated proof of arbitrary BF16 arithmetic.

BF16 acceleration is enabled by default on the ordinary TP1 and TP2 query-fallback performance paths. The reference benchmark disables reduced-precision BF16 reduction in both engines. Live BF16 performance serving also disables that worker flag unless `LIGHTHEAD_PRESERVE_MATMUL_PRECISION=1` is set. Strict retains explicit BF16 opt-in.

BF16 TP2 defaults to query fallback with three-stage progressive INT5 and native seed projection; INT6/7 can be explicitly selected. The same 16-bit wire layout
carries native BF16 bits rather than converting to FP16. Unsupported paths
remain stock. See the TP2 example below.

### Decode batches above 16 rows

`M` is the number of rows entering the LM head for a step. In ordinary
one-token decode it equals the number of decoding requests. Speculative
verification can project multiple rows per request, including the bonus-token row.

- For ordinary serving, the default `LIGHTHEAD_MAX_M=16` selects shapes from M=1 up to the lower
  of 16 and the engine limit.
- For ordinary serving with `--max-num-seqs 64`, set `LIGHTHEAD_MAX_M=64`
  to select M=1–16 plus M=32 and M=64. Performance pads intermediate M without adding captures.
- Set `LIGHTHEAD_BATCH_SIZES` to select other exact row counts within the limit.
  For example, `LIGHTHEAD_BATCH_SIZES=16,24,32,48,64` selects those shapes
  with `LIGHTHEAD_MAX_M=64` and `--max-num-seqs 64`.

Speculative serving automatically adds exact target shapes based on vLLM's
maximum requests and configured draft widths. It captures every small shape
up to 16, then uses power-of-two request counts and the largest request count
that fits each width. For example, 32 requests and three draft tokens select
M=1–16, 32, 64 and 128. An explicit `LIGHTHEAD_MAX_M` or
`LIGHTHEAD_BATCH_SIZES` can limit startup work and graph memory.

In default `LIGHTHEAD_MODE=performance`, ordinary TP1 sampling uses the
smallest independently Native-qualified capture Q >= actual M. For example,
M=21 uses Q=32 by default when qualified (Q=24 only if explicitly captured). The existing staging kernel copies real rows
and duplicates one valid row (including seed, position and sampling parameters)
for the Q-M dummy rows. All existing candidate bounds, capacity checks and
dense/sampler fallback routes remain active for the captured shape. Only the
first M sampled tokens are returned. No dummy requests are added to vLLM's
scheduler or KV cache. FP16/BF16 GEMM results for a different M can differ in
rounding from the original M-row stock projection: this mode does not claim
bitwise equivalence to the unpadded stock run.

Set `LIGHTHEAD_MODE=strict` (benchmark: `--lighthead-mode strict`) to
disable M padding. Only an independently qualified exact shape is eligible;
otherwise use the original vLLM path. Strict retains the prior exact-shape
arithmetic and fallback contract, not a blanket guarantee of end-to-end
determinism (including vLLM sampling/transformer kernels). Detailed
`verify_same_state.py --audit-head` automatically uses strict. For TP>=2
and speculative serving, strict uses stock rather than a relaxed fast route.
TP2 performance and speculative performance retain their existing shape policy.

`--max-num-seqs` still controls scheduler capacity independently. If no
qualified capture >= M exists, or request/shape checks fail, use stock.
Each qualified shape needs a graph and scratch space. Performance does not
implicitly add intermediate captures. For tighter memory budgets, try
`LIGHTHEAD_BATCH_SIZES=1,2,4,8,16,32,64` (benchmark: `--head-shapes 1 2 4 8 16 32 64`)
with `LIGHTHEAD_MAX_M=64`; intermediate real M still use padded dispatch.
Extra captures such as 24, 40, 48 and 56 are opt-in and may increase startup time
and VRAM. Qualification can further limit which shapes become available.
TP1 public startup logs GPU memory before Native qualification and before/after
individual captures; `startup.json` contains `capture_memory_by_m` for successful
ordinary Head startup. These are allocator/device snapshots, not guaranteed
peak memory or a promise that every engine configuration fits.

Benchmark `fallback_by_shape.csv` reports real M, capture_m, padded_steps,
padded_actual_tokens and padding_rows (extra computed rows). Route counts,
attempted coverage and fallback percentages count only actual output rows.
The candidate union is the physical capture's union, attributed to the real M.

With the default 32 seeds, M=64 reaches the ordinary 2,048-entry seed-union
limit. Speculative targets use a separate 4,096-entry limit for up to M=128.
FP16 TP1 fixed-batch tests covered M=32 and M=64. Large-M dynamic serving
and TP2 performance still need GPU validation.

### GPU validation commands

The following examples are intended as first tests, not measured results.
Check the `startup.json`, `summary.csv`, worker logs and verification coverage
rather than accepting all-fallback matches as acceleration.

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
strict and TP2 can bypass unlisted shapes. To test exact intermediate shapes,
include all M you want qualified and budget GPU memory accordingly. For TP2 FP16, use `--tp 2`, two visible GPUs and
omit `--audit-head` (the TP1-only detailed audit); same-state native sampling
verification is available without that flag.

### Top-p only and workspace

Finite top-k with top-p is supported subject to the existing certificate and
request eligibility. Unlimited stochastic top-k (e.g. `top_k=-1`) uses Vanilla;
no sparse top-p-only certificate is implemented. Greedy is a separate case.
With private workspace each captured M owns graph-local scratch buffers. For
Qwen3-8B, four FP32 and two INT32 candidate arrays alone require 24*M*151936 bytes.
Explicit fixed-address scratch sharing is enabled by default for TP1 Lt. Set
`LIGHTHEAD_SHARE_WORKSPACE=0` to restore private scratch, or `=1` to opt in
for the public TP2 collective graph. This shares the six
candidate arrays, seed/final packed weight scratch and cuBLASLt workspace
between serial head replays. Logical shapes, strides, capacity selection and
arithmetic are unchanged. All other graph-private allocations, output tokens,
sampler state and counters remain independent. The restored Lt descriptors are
rechecked using the actual shared gather and workspace addresses.

TP1 pins shared execution to its first live host thread/CUDA stream; other
streams use the original runner. TP2 relies on its existing serialized
collective graph readback. No new GPU wait or per-token allocation is added.
Graph allocator-pool sharing is deliberately not enabled. Shared audit buffers
are only valid until the next shared head execution. The public audit consumes
them before the next replay. Do not use the arena for overlapping replays.

Use `--workspace shared` or `--workspace private` in `benchmark_speed.py`.
`verify_same_state.py --from-run ...` inherits the workspace mode; an explicit
`--workspace` can override it. `summary.csv` records the
maximum per-rank additional allocated/reserved bytes and shared arena bytes;
`startup.json` and `result.json` retain rank-specific values. These are PyTorch
allocator measurements at head initialization, not total GPU memory or actual
KV cache capacity. TP1 offline FP16 E2E tests passed for dynamic M<=16 and fixed M=32/64.
Dynamic serving (including async scheduling), TP2 sharing and BF16 sharing
still require GPU validation.

### TP1 GPU stage profiling (developer benchmark)

Use the existing `--tp-profile` switch with TP1. It is diagnostic only: CUDA
events and replay-end synchronization change host scheduling, so do not use
the resulting tok/s as normal throughput measurements. The default unprofiled
serving/benchmark path creates no timing events and does not synchronize for
this feature. Example with a staggered MoE workload and the same qualification
buckets as a padding experiment:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/benchmark_speed.py \
  --model Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 --dtype half --tp 1 \
  --assume-rn --max-m 64 --batch-sizes 1 16 32 64 \
  --head-shapes $(seq 1 16) 24 32 40 48 56 64 \
  --max-model-len 1024 --output-len 128 --warmup-output-len 32 \
  --waves 1 --stock-repeats 1 --speed-repeats 1 --tp-profile \
  --out runs/moe_tp1_profile
python scripts/summarize_tp1_profile.py runs/moe_tp1_profile
python scripts/summarize_tp1_profile.py runs/moe_tp1_profile --by-shape
```

The run writes `profile_summary.csv` (per concurrency, route, repeat and
all_observed totals) and `profile_by_shape.csv` (actual M, capture M and route),
plus per-case diagnostics JSON containing timing distributions. Stock projection
and sampler spans time the real model runner. Captured spans cover coarse,
seed preparation/gather/FP16 GEMM/interval, screening/refinement, validation,
union planning, native rescore, dense head fallback, compact sampling,
candidate rescue, dense sampling and full dense recomputation, as well as
staging and total graph/runner time. Fused screening/refinement is reported as
a single span. Each timing is in microseconds; conditional spans include
dispatch costs even when the branch is not taken. Overlapping spans
(`seed_total_gpu_us`, `screen_refine_gpu_us`, `graph_gpu_us`,
`runner_gpu_us`) must not be summed. `*_samples` columns give the denominator
of each mean; missing timings are blank, not zero. Aggregate means are
sample-weighted; p95 is available only by shape and route.

`actual_rows` excludes padding, `padding_rows` counts extra physical rows,
and candidate statistics exclude dummy rows (packed union counts physical
capture rows). Routes distinguish compact success, compact sampler rescue,
split-tie recomputation, head rejection, sampler rejection and bypasses.
`all_observed` includes stock bypass/prefill sampling invocations, not the
transformer body. The profiler checks captured attempts and compact success
against the normal counters. Use `--fixed-m` for a separate fixed-M benchmark.
TP1 timed diagnostics currently support fixed-capacity fixed-request graphs,
not speculative or full-head audit execution. TP2 profiling is unchanged.

### Compact TP1 CUDA graph storage

Ordinary TP1 performance mode now defaults to `--graph-memory compact`
(`LIGHTHEAD_GRAPH_MEMORY=compact` for serving). Use `--graph-memory legacy`
to reproduce the previous graph layout. Strict mode defaults to legacy; TP2
and speculative paths keep legacy. Explicit compact on TP1 strict or
`--audit-head` is supported for same-state verification.

Compact mode does not relax head bounds, sampler certificates, tie handling or
the native FP16/BF16 projection. It uses separate, shape-contiguous views of
the fixed-address workspace for raw dense logits, filtered FP32 logits, seed
mask and final mask when `--workspace shared` is enabled. The existing
thread/stream admission guard remains mandatory; sampler tokens, request
state, route counters and graph allocator pools remain private. Do not assume
scratch output from an older replay remains valid after another shape runs.
No shared CUDA graph allocator pool is introduced.

Fixed-request capture consolidates the duplicate dense native sampler
branches for head rejection and sampler rejection/split tie. The candidate
native rescue remains independent, and a split tie still triggers stock
recomputation for the whole batch. Dynamic serving already has a common
dense fallback body. Eager warmup and native recheck cache is reclaimed
only at startup. Compact startup replays all qualified M in different orders,
checks forced fallback projection bits and tokens, and compares repeated
normal replay tokens. Any failed check aborts initialization.

In compact TP1 profiles, `dense_recompute_gpu_us` contains the common dense
head + native sampler conditional, including head rejection; the old
`dense_head_gpu_us` and `dense_sampler_gpu_us` boundaries no longer contain
the full separate dense calls. Compare the total dense fallback spans for
legacy vs compact. Use regular speed runs for throughput comparisons.

For an A/B memory test use the identical command, shapes and workload with
`--graph-memory legacy` and `--graph-memory compact` and different output
directories. `startup.json` records `graph_memory`,
`capture_memory_by_m`, `additional_allocated_bytes`,
`additional_reserved_bytes` and `compact_cross_shape_checked_ms`.
For exact-state audits:

```bash
python scripts/verify_same_state.py --from-run runs/moe_tp1_profile \
  --batch-sizes 1 16 32 64 --assume-rn --audit-head --graph-memory compact \
  --out runs/moe_tp1_compact_audit
```

Startup tests are empirical, not an all-input guarantee; GPU A/B testing
is required before treating the compact layout as validated. The original
strict graph remains available without compact memory.

### TP1 startup quantization memory pressure

The public TP1 path now bounds unused allocator cache during offline weight
fitting, before any persistent LightHead graph capture. It retains the original
512-row batches, FP64 fitting, scale candidates, strict bounds, and stored
quantization payload. A startup-only guard checks device free/allocated/reserved
memory between fitting trials and row chunks; it synchronizes and releases
unused cache only under pressure and at major stage boundaries. The guard does
not change allocator configuration or free live model/graph tensors.
If synchronized reclaim still leaves critically low free memory, startup
fails with the metadata phase instead of retrying allocation indefinitely.

`worker.log` contains `[LightHead] metadata memory` stage snapshots.
`diagnostics.json` / `startup.json` record `metadata_memory` with sampled
peak reserved/allocated bytes, minimum free bytes and reclaim counts. These
are sampled values, not a CUDA allocator global high-water mark. This
change is independent of `--graph-memory compact/legacy` and does not
introduce any decode-time synchronization. Other research constructors and
TP2 retain their existing startup behavior.


### TP1 performance: mixed prefill and active-row graphs

Ordinary fixed-request TP1 performance mode can now use LightHead on mixed
prefill/decode steps, including the first output token, when all scheduled
requests satisfy the existing fixed sampling policy. Capture dispatch uses
`input_batch.logits_indices.numel()`, never the number of scheduled transformer
tokens. Existing actual sampler, tensor, request, speculative, and workspace
guards still apply. Unsupported or unqualified steps use Stock. Dynamic
serving already selects its shape from the actual logits rows; its existing
eligibility rules are unchanged. Strict and TP2 paths are unchanged.

For padded captures, the staged GPU actual-M scalar gates screening,
refinement, validation, candidate union, rescore packing and compact sampling.
Inactive rows do not contribute candidates, errors or sampler fallback
decisions, even when reusing shared scratch from a larger replay. The coarse
Humming and qualified seed/final GEMMs still use their original fixed capture
shape, as do rare dense fallback operations. Only captures that may actually receive smaller qualified requests use the
active-row variant. Startup probes shrink and grow the actual M on these
existing graphs and compare real-row tokens and dummy candidate counts.
No additional graph captures, decode-time GPU synchronization, or changes to real-row bound arithmetic are introduced.
Performance mode still does not promise bitwise equality to a different
stock GEMM shape. GPU regression tests require CUDA and vLLM.

Both optimizations are enabled by default in ordinary TP1 performance mode.
For standalone serving ablations set `LIGHTHEAD_MIXED_PREFILL=0` (fixed
request policy only) or `LIGHTHEAD_SKIP_PADDING_ROWS=0`. The offline benchmark
instead takes `--no-mixed-prefill` and `--no-skip-padding-rows` because it
sanitizes environment variables. Its fallback summary reports
`mixed_prefill_attempted_steps`, `mixed_prefill_attempted_rows` and
`skipped_padding_rows` (row slots skipped by row-local kernels, not GEMM
rows eliminated). These are LM-head rows, not transformer prefill tokens.


### TP1 performance: bounded query rescue and pruned screening

For ordinary compact-memory TP1 performance captures M >= 16, a valid head
with 1–4 inconclusive top-p certificates and at least one already-certified
row now has a separate GPU conditional body. It gathers those queries into
four slots, recomputes full-vocabulary FP16/BF16 logits and calls the same
Native sampler with the corresponding RNG states and positions. Only those
tokens are overwritten. The existing full-batch routes remain for invalid
head/contracts or larger rescue counts. The partial sampler reuses the first
four rows of the dense filter scratch. Its conditional body can still require
additional private capture workspace. No new graph shapes are introduced.

This is a **performance-mode** optimization: changing the dense GEMM and
sort shape can change rounding or tie resolution. Strict mode retains its
original fallback. Check accuracy with same-state verification, not just
independent E2E text comparison.

Fixed-cutoff performance graphs also suppress writes of initial bounds that
are already strictly below the threshold (except seeds and invalid lanes).
Final validation only loads live bounds. Full head audit, snapshot and
dynamic large-K paths retain dense bounds.

Ablations: `--no-tp1-query-rescue` / `LIGHTHEAD_TP1_QUERY_RESCUE=0`;
`--no-tp1-prune-bounds` / `LIGHTHEAD_TP1_PRUNE_BOUNDS=0`. The worker logs enabled
capture shapes. Route 5 means partial dense rescue. `dense_fallback_rows`
counts actual dense queries, `query_saved_rows` counts certified rows spared
by this route, and `query_rescue_steps` counts its invocations.
`full_stock_rows` still counts whole-batch fallback rows.

Run speed first, then separately use `--tp-profile` if stage timing is needed.
```bash
CUDA_VISIBLE_DEVICES=0 python scripts/benchmark_speed.py \
  --model Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 \
  --tp 1 --batch-sizes 1 16 32 64 --max-m 64 \
  --head-shapes $(seq 1 16) 32 64 \
  --input-len 128 --output-len 128 --max-model-len 1024 \
  --waves 1 --stock-repeats 1 --speed-repeats 1 --assume-rn \
  --out runs/moe_tp1_query_rescue

CUDA_VISIBLE_DEVICES=0 python scripts/verify_same_state.py \
  --from-run runs/moe_tp1_query_rescue --batch-sizes 16 64 \
  --out runs/moe_tp1_query_rescue_accuracy --assume-rn
```


### Experimental Gemma 4 / Qwen3.8 / Qwen4 adapters

Gemma 4 uses a tied floating embedding/head and a final logit softcap.
The TP1 progressive path now supports both FP16 and experimental BF16
softcap, including ordinary dynamic sampling. The raw interval proof is
unchanged: the cutoff is lowered to the first representable raw logit
with the same rounded softcap value, then the retained logits and dense
fallback are transformed exactly as in the reviewed LogitsProcessor.
The adapter is fingerprinted, and startup verifies the raw and
transformed projection. Ordinary TP2 query fallback also supports this adapter; speculative
softcap acceleration remains unsupported. This is not a claim of end-to-end bitwise identity on MoE.

An initial BF16 evaluation on one 48 GiB GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/benchmark_speed.py \
  --model InfiniCloud/gemma-4-26B-A4B-it-GPTQ-INT4-G64 \
  --dtype bfloat16 --tp 1 --batch-sizes 1 16 --max-m 16 \
  --head-shapes $(seq 1 16) --input-len 128 --output-len 128 \
  --waves 1 --warmup-output-len 64 --max-model-len 1024 \
  --stock-repeats 2 --speed-repeats 1 --assume-rn \
  --out runs/gemma4_tp1_bf16

CUDA_VISIBLE_DEVICES=0 python scripts/verify_same_state.py \
  --from-run runs/gemma4_tp1_bf16 --out runs/gemma4_tp1_bf16_same_state --assume-rn
```

The GPTQ body checkpoint must retain the floating embedding/head.
The offline Gemma 4 benchmark automatically sets vLLM `language_model_only=True`
for the stock, LightHead and same-state arms. This avoids unused media encoder
budgets without increasing `max_num_batched_tokens`. Live multimodal serving
is not changed. Use a fresh output directory when retrying a failed run.
Inspect `fallback_summary.csv` and `accuracy.csv` (same hidden state) before
increasing concurrency. The above model/GPU combination is not yet GPU-tested.

The Qwen3.8-Flash-Next (`qwen4_exp`) and released Qwen4 MoE
(`qwen4_moe`) configurations have an explicit TP1/TP2 adapter for the NVIDIA
`Qwen4ExpForConditionalGeneration` / `Qwen4ExpForCausalLM` implementation.
For these architectures the final hyper-connection mixer has no single
`model.norm.weight`; use uniform channel-ranking weights instead. Bounds
still use the real projection and hidden states. The loaded Head must be floating. Performance preflight defers tensor-name and alias resolution to vLLM; the live hook checks the actual Head layout, compatible model-state projection and native projection. Strict mode also checks checkpoint names and concrete classes. Qwen4 MoE requires a vLLM build whose
registry recognizes `Qwen4MoeForConditionalGeneration` and whose runner API
is compatible with LightHead. Performance mode no longer pins the vLLM
version string. A compatible build and real GPU
validation are required before claiming runtime support. Ordinary TP2 has a guarded experimental path; speculative acceleration
for the new Qwen families remains disabled.


To diagnose excessive Gemma 4 (or other TP1) candidate unions, pass
`--tp-profile --tp1-candidate-oracle` to the benchmark. The oracle computes
stock raw logits on the same captured hidden states **after** all GPU timing
events. It records the true raw and transformed top-k unions (including
cutoff ties), exact seed cutoff, seed lower-bound cutoff, widened cutoff,
actual packed union, capacity overflow and validation flags. Intermediate
union counts include the unconditional seeds. Unqualified/domain-invalid
inputs are counted as skipped, not silently interpreted as candidate counts.
Read `candidate_oracle.csv` for the per-actual-M/route means. This is an
untimed diagnostic of candidate quality; the extra dense work may perturb
subsequent scheduling/cache state. Do not use its throughput to rank kernels.


#### Gemma 4 coarse screening ablations

The candidate oracle found nearly ideal seed selection and negligible softcap
widening, but many excess candidates from the residual interval. Compare
`--progressive-base-bits 7` (INT7 with the existing three sign refinements)
and `--split-int8-high-bits 8` (direct INT8, no residual pass) against default
INT5. INT6/7 with three residual planes also supports ordinary TP2. BF16 direct INT8 uses BF16 Humming scales,
both exact and rounded dequantization envelopes, the same BF16 outward
residual allowance and raw-domain softcap proof; BF16 split low digits,
and speculative direct INT8 are not enabled for BF16.
Retain the default capacity, seed count, and sampling policy for comparison.
Use ordinary unprofiled benchmarks for tok/s and then the candidate oracle
separately if needed. These are experimental ablations, not a new default
or GPU-validated speedup claim.


#### TP2 Gemma 4 / Qwen3.8 / Qwen4 (experimental)

No change to the default three-stage refinement or the TP1 pilot.
For ordinary TP2, keep the real vocabulary shards, locally qualify native
GEMMs, agree on dtype/softcap across ranks, and verify the actual model-state
projection against each rank's native head before capture. For Gemma 4,
widen the raw seed threshold before the global MAX reduction, send raw native
16-bit scores, then apply the exact softcap to valid entries after decoding.
The fixed wire width and the original query-local dense rescue are retained.
The packet is value-top-k up to relaxed rounding and cutoff ties, not a
strict identical-token guarantee. Same-state verification and the untimed
query-shadow audit remain separate from the speed measurement.

```bash
CUDA_VISIBLE_DEVICES=0,1 python scripts/benchmark_speed.py \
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

The G64 GPTQ Gemma 4 26B checkpoint used in the TP1 example fails stock
vLLM TP2 loading with Marlin: the shared MLP down projection has K=2112,
so K per shard is 1056, which is not divisible by 64. Do not change the
checkpoint's quantization group size in config.json. The FP8 dynamic model
above uses per-channel scaling and its model card describes TP2 serving;
`--linear-backend auto` allows vLLM to select an appropriate FP8 kernel.
An alternative is the original `google/gemma-4-26B-A4B-it` BF16 checkpoint
if memory permits. Keep the same checkpoint/backend for stock and speed.

For a supported Qwen3.8/Qwen4 checkpoint, replace the model ID and choose
its native supported dtype; start with the usual INT5 (remove
`--progressive-base-bits 7`) unless the pilot suggests otherwise. For live dynamic serving the `direct_fused` query-local route is selected automatically (global threshold is currently fixed-request diagnostic only). BF16 is automatically enabled in ordinary performance mode, subject to the arithmetic domain and precision requirements. TP>=4, speculative decoding for these
new families, and strict TP2 equivalence are not supported here. GPU
execution and performance need validation on the target build/GPU.

#### Lightweight TP1 coarse setting pilot (experimental)

The standalone pilot loads one **stock** vLLM engine and collects a few real
decode hidden-state batches per requested M. It computes native raw logits
once per batch, includes their exact top-score/softcap cutoff IDs in a census
stratum, and draws a uniform vocabulary sample from the complement. It fits
the regular LightHead metadata only on that shared panel, once per width,
and reads successive screening snapshots from INT5/6/7 (one, two, three
residual planes) and direct INT8. The pilot uses Torch native-16-bit seed GEMM,
not production Native Lt qualification. It allocates no production Head graphs.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/select_coarse.py \
  --model InfiniCloud/gemma-4-26B-A4B-it-GPTQ-INT4-G64 \
  --dtype bfloat16 --batch-sizes 1 16 --steps-per-shape 4 \
  --sample-vocab 8192 --assume-rn --out runs/gemma4_pilot
cat runs/gemma4_pilot/pilot_summary.csv
cat runs/gemma4_pilot/recommendation.json
```

`--sample-vocab` is the random complement sample size, not the total panel;
the exact top-score stratum and at most 127 alignment rows are additional.
`--seed-panel-k` (default 64) sets the raw top-score stratum per query.
`--max-forced-vocab` puts a ceiling on the additional stratum. All requested
shapes must yield the requested real decode batches; no fabricated hidden
states. Pilot time includes fitting, but is not a throughput measurement.
Per-batch and per-M reports distinguish actual sampled candidates, estimated
full-vocabulary union, approximate Wilson upper estimate, heuristic costs and
validation flags. Union estimation uses a single per-vocabulary-ID indicator,
not a sum over queries. The projected counts and Wilson limits are NOT runtime
certificates: a sampled seed selection and fitted residual diagonal differ
from a full vocabulary fit, and few prompts cannot establish a fallback rate.
An invalid sampled variant is excluded; the best per M and the equal-M-weight
global ranking use a byte/traffic cost model with explicit heuristic multipliers
(`--refine-multiplier`, `--uncertain-penalty`), not calibrated GPU elapsed time.
The report includes executable benchmark flags. A score >= 1 does not predict
a head gain in this model. Use the same requested shapes in speed evaluations,
then same-state verification. For further evidence, increase the number of
pilot batches/sample rows. Do not enable a new default based only on this pilot.

Progressive depths are now selectable for ordinary TP1 using
`--progressive-base-bits 5|6|7 --progressive-refinements 1|2|3`
(individual arguments require one numeric value each). Serving uses
`LIGHTHEAD_PROGRESSIVE_BASE_BITS` and `LIGHTHEAD_PROGRESSIVE_REFINEMENTS`.
One residual uses the existing single-plane traversal; two and three use the
existing fused traversal. Default INT5/3, native qualification, outward
bounds, and fallback remain unchanged. Only the selected variant need be
constructed in the actual benchmark/server. The one/two-plane live paths
and pilot require real GPU validation.
