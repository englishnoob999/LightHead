# HTTP serving benchmark

Compare LightHead with the installed vLLM native Triton top-k/top-p sampler
using OpenAI-compatible HTTP requests. This is a throughput comparison, not a
same-state token-agreement test. The [offline results](BENCHMARKS.md) and
[verification instructions](DEVELOPMENT.md) remain separate.

## Method

- Plain decoding or EAGLE3 (greedy draft only), temperature 0.6, top-k 20, top-p 0.95 on the target.
- Spec-Bench, 128 requests, max output 256 tokens, concurrency 1/8/16/32.
- One repetition per arm and concurrency by default. Use `--repeats 3` for final reports (median output token/s).
  Record the range and request count; retain the original client/server logs.
- Both timed arms use the same server command, CUDA Graph mode
  `FULL_AND_PIECEWISE` and async scheduling for ordinary decoding; `PIECEWISE` and the installed engine's scheduling default for EAGLE3, cache budgets,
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
`--concurrency 1 16 32 64` to reproduce older C64-capacity runs; do not
mix results across different server capacities. A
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

Use the original run's explicit `--concurrency` if it differs from the current default.
This skips both Stock startup and its untimed witness, copies the existing
Stock measurements and dispatch evidence, and records their provenance in
the new manifest. A changed workload, checkpoint, native sampler environment,
or server configuration requires a fresh Stock run. Use a new output directory.
For final controlled comparisons, prefer freshly measured pairs.

## EAGLE3 serving benchmark

Use a compatible draft checkpoint. The target stays stochastic; only the
draft is greedy. The target captures up to `(1 + num_speculative_tokens) * max(C)`
logits rows (128 for three draft tokens and C32). On TP1 both target and draft
are enabled, using PIECEWISE graph mode to keep the draft sampler outside
vLLM's full draft graph. Currently the progressive speculative path uses INT5.

```bash
MODEL=InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128
DRAFT=BLR2/Eagle3-Qwen3.5-9B

python scripts/benchmark_serving.py \
  --model "$MODEL" --draft-model "$DRAFT" --devices 0 --tp 1 --dtype half \
  --kv-cache-gib 8 --gpu-memory-utilization 0.9 --platform L40S \
  --out runs/server_l40s_spec/qwen35_9b_tp1

python scripts/benchmark_serving.py \
  --model "$MODEL" --draft-model "$DRAFT" --devices 0,1 --tp 2 --dtype half \
  --kv-cache-gib 8 --gpu-memory-utilization 0.9 --platform L40S \
  --out runs/server_l40s_spec/qwen35_9b_tp2
```

TP2 EAGLE3 uses the finite-top-k sharded stochastic target path with the
Native compact greedy draft by default. For the target, each rank sends certified local top-k values and
cutoff ties. Qualified shapes reuse the TP1 compact verifier and native RNG,
with row-local Native head/sampler rescue and original-vocabulary fallback.
An incomplete head packet after rescue triggers the original full native
projection on both ranks. Neither arm changes the target to greedy. A compatible vLLM
draft/target TP configuration is required. The TP2 target route is experimental
and must pass GPU same-state shadow checks before reporting exact agreement.
Use the same command with `--spec-shadow --concurrency 32 --num-prompts 32
--output-len 128` and a new output directory for an untimed LightHead-only
audit. Inspect `shadow_accuracy.json`, including `compact_rows`,
`sampler_rescue_rows` and `native_packet_rows` for TP2. Add `--spec-timing`
to that diagnostic run for local head, packet gather and verifier timings
(`grep 'TP2 spec timing' <run>/lighthead/server.log`). The timed benchmark
does not enable this instrumentation. Use `--tp2-spec-legacy` to ablate
row-local and compact verification. The audit is excluded from throughput tables. The summary records the observed target/draft replay evidence
separately from startup qualification; these are run-level observations,
not a per-concurrency fast-path fraction. Use `--num-speculative-tokens` to
change the proposal count and `--repeats 3` for final reporting. Keep Spec
and plain runs separate when comparing gains.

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

### Overnight L40S matrix (Qwen3.5-9B / Qwen3.6-35B / Gemma4-26B)

Run all eight paired HTTP experiments (16 timed Stock/LightHead server
configurations) sequentially from the benchmark container:

```bash
python scripts/benchmark_matrix.py --out runs/server_night
```

For the 12-pair final L40S comparison, add Gemma 4 E4B QAT INT4
(ordinary BF16 TP1/TP2) and the locally converted Qwen3.6-35B EAGLE3
checkpoint (TP1/TP2). These are opt-in to preserve the original eight-pair
matrix and existing resume manifests:

```bash
python scripts/benchmark_matrix.py --out runs/server_final \
  --include-gemma-e4b --qwen36-draft "$PWD/drafts/qwen36_eagle3_vllm" \
  --concurrency 1 8 16 32 --repeats 3
```

Use --matrix-case gemma4_e4b_plain_tp1 gemma4_e4b_plain_tp2 together with
--include-gemma-e4b for only the new E4B cases (use a distinct output directory).
The Qwen3.6 draft must already have been converted to the installed vLLM layout.
Do not change the checkout or vLLM version while collecting the final matrix.



For a detached overnight run:

```bash
nohup python scripts/benchmark_matrix.py --out runs/server_night > server_night.log 2>&1 &
```

The matrix contains Qwen3.5-9B GPTQ INT4 with plain / EAGLE3 (3 greedy draft
tokens, stochastic target), TP1 / TP2; Qwen3.6-35B-A3B AWQ and
Gemma4-26B-A4B AWQ with plain decoding, TP1 / TP2. TP2 EAGLE3 currently
requests Native compact greedy draft and the LightHead target path when qualified.
All cases use C=1,8,16,32, 128 Spec-Bench requests, max 256 output tokens,
temperature .6, top-k 20, top-p .95, one timed repeat, and the L40S memory
settings above. TP1 uses GPU 0, TP2 GPUs 0,1 (override `--devices` if
needed). Use `--repeats 3` for additional samples. No accuracy audit or
paired timing probe is enabled. Experimental fused restoration is off and Spec
sparse Native union is on by default in this matrix.

The runner preserves every attempt with its own logs, enforces startup
and client deadlines, and proceeds to the next pair if one fails. An
untimed sampler witness failure is labeled unverified Stock rather than
preventing the timed run. Stop other vLLM servers on port 8000 first.
Re-running the same command and output directory resumes only unfinished
pairs; completed ones are validated and skipped. Failed cases can be
retried in the same invocation with `--retries 1`.
Use `--dry-run` to inspect the eight exact commands.

Results are refreshed after each pair in
`runs/server_night/matrix_summary.md` and `matrix_summary.csv`.
The manifest records per-case attempts and output paths. A completed
pair includes actual serving evidence and Stock sampler attribution;
a missing fast-path qualification is flagged, not silently presented
as successful acceleration.

### TP2 dynamic serving diagnosis and route parity

Ordinary TP2 serving now uses `direct_fused_global` by default, the same
shared safe cutoff as the earlier fixed-request TP2 benchmarks. Its first
MAX collective remains unconditional, followed by the same packet gather
and metadata agreement checks. Dynamic request parameters and padded rows
are supported. Use `--tp2-query-mode direct_fused` for the local-only
cutoff ablation. Complete candidate packets that fail only the stochastic
certificate can use bounded installed-Native sampler rescue; malformed
packets and unproven tie cases still go to Stock.

Use a real server shadow check (no offline reference-mode switch):

```bash
python scripts/benchmark_serving.py \
  --model InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 \
  --devices 0,1 --tp 2 --dtype half --platform L40S \
  --tp2-serving-shadow --concurrency 32 --num-prompts 32 --output-len 128 \
  --out runs/tp2_serving_shadow
cat runs/tp2_serving_shadow/shadow_accuracy.json
```

For sampled stage profiles, use `--tp2-serving-profile` instead and a
fresh output directory. Both modes are diagnostic-only and deliberately
do not produce throughput summaries. Their logs report per-M attempts,
fast/dense/full-Stock rows, sampler rescues, and route-specific CUDA-event
spans. Shadow checks compare Native on the same selected hidden states,
actual request parameters, seeds and positions, with rank agreement.
A pass requires at least one checked accelerated row and zero observed
mismatches; it is not a substitute for the coverage counters.

TP2 speculative target still uses its separate vocabulary-shard packet
projection and the Native compact greedy draft when qualified. Use `--spec-shadow --spec-timing` for
its same-state and stage diagnosis. Startup qualification is not evidence
of actual runtime fast-path coverage. TP2 speculative high-M qualification
tries direct row-local rescore, row-local Native union, and legacy Native
union independently. No shape that only emits sentinels is counted as
ready. Local dense rescue selects the smallest independently qualified
Q (4/8/16/32 where available) and then uses the original M-row local
projection for remaining missing packets; already valid packets are retained.
Inspect `TP2 speculative qualification`, `TP2 spec packet` and
`TP2 spec local rescue` logs for actual coverage.

### TP2 greedy draft (Native compact default)

Compatible FP16 TP2 EAGLE3 benchmarks enable Native compact by default.
The target remains stochastic. The draft evaluates the original local
FP16 head, then emits a single mapped-token / FP16 score word per rank
and row instead of gathering full draft logits. Use `--no-tp2-spec-draft`
to restore the original vLLM draft, or `--tp2-spec-draft-mode certified`
to explicitly enable experimental directed interval screening.
Certified mode shares the global lower cutoff at Q >= 16 and uses
GPU-local actual-M Native fallback for unresolved rows. Neither option
changes Stock.

Run `--spec-shadow --concurrency 32 --num-prompts 32 --output-len 128`
without Stock reuse before timing. Inspect `shadow_accuracy.json` for
draft checked/mismatched rows, certified local rows and
`draft_certificate_observed`; `TP2 draft paired timing` lines compare
the same-state compact draft and original native consumer. A timed run
must omit shadow. Native compact is the default after the L40S TP2 EAGLE3
throughput experiment; certified screening remains an opt-in ablation.
Check actual Native compact replay and same-state agreement for each new workload.


### Experimental native MTP matrix (Qwen3.8 / Qwen4)

Qwen3.8-27B and Qwen4-35B-A3B have native MTP, rather than requiring an
external EAGLE3 checkpoint. Qwen3.8 uses FP16/INT5 target acceleration
with an unchanged greedy Native draft. Qwen4 QSA requires BF16: its plain
and MTP cases use BF16/INT7. Experimental BF16 MTP uses the original
BF16 Native projection/candidate values, BF16-preserving TP2 packets,
and the existing FP32 stochastic rejection implementation. FP16-only direct
rescoring remains disabled; Native qualification and bounded BF16 inputs
/temperature still apply. GPU qualification on Qwen4 is required. The BF16 worker retains the ordinary
BF16 reduced-precision reduction guard; the MTP draft algorithm itself is not modified.
For the ordinary Qwen4 TP2 bottleneck, use
`python scripts/profile_decode_stages.py --case qwen4_35b_plain_tp2 --out runs/qwen4_stages`
(the diagnostic keeps the device recovery route).
MTP uses two draft tokens by default. Qwen4 requests MTP index sharing.
Every MTP pair measures Stock first, saves its results, then runs an untimed
same-state target audit. By default only a passing same-state audit permits LightHead timing;
failed audits retain a Stock-only row and no gain. For exploratory throughput only,
pass `--skip-mtp-shadow` to reuse Stock and omit the separate full-workload
audit. The report labels skipped and previously failed audits; do not use these
rows as exactness evidence. Startup qualification and replay checks remain. Resume reuses the saved
Stock with the original configuration checks. This is experimental; do not
call an unqualified/bypassed run a LightHead speed result.

```bash
python scripts/benchmark_matrix.py --modern-qwen --repeats 1 --out runs/qwen_mtp_bf16
```

Use --qwen4-model to choose an alternate local/Hub Qwen4 checkpoint with
native MTP. The default AWQ checkpoint relies on a compatible Qwen4 PLE
loader. GPU memory admission, model-state compatibility and target replay
must all qualify. No MTP draft acceleration is claimed.

### Experimental BF16 Stock precision

`--bf16-stock-precision` (also available in `scripts/profile_decode_stages.py`)
sets `LIGHTHEAD_EXPERIMENTAL_BF16_STOCK_PRECISION=1` only on the LightHead
arm. It leaves the worker's PyTorch BF16 reduced-precision reduction permission
unchanged, as in Stock. The isolated Native qualification compares full Stock
projection bits and ordered CUDA kernel signatures with the permission enabled
and disabled; the live worker restores the imported descriptor and fresh
checks using its original setting. Only a matching FP32-reduction descriptor
(no split-K or compute-type split-K) is accepted. Unsupported or unknown
reduction schemes fail closed. Signature-only or bitwise-only fallback is
not accepted in this experiment, and only exact-M qualified replay is enabled.
This does not prove all-input identity of opaque kernels or implement bounds
for actual BF16 intermediate reductions. No change to the legacy default.

### Model graph breakdown

For ordinary TP2 decode, use `scripts/profile_decode_stages.py --model-graph-breakdown`
(with `--bf16-stock-precision` when testing BF16 parity). This adds current-stream
CUDA events directly around the model's Python CUDA Graph replay calls, excluding
sampler replay, and samples host wall time in the execute wrapper and LightHead
scheduler eligibility policy. It reports observed graph coverage, graph timing,
time before the first replay and remaining model/other time after/between
replays, context lengths, and host times. Unobserved graph calls or other-stream
replays are not zeros. Host times overlap GPU spans and are not additive;
this is diagnostic, not a throughput measurement. It does not change serving
routes or introduce CUDA synchronization.


To distinguish initialization effects from runtime sampling effects, add
`--initialized-stock-only` to the ordinary TP2 model graph profile. The worker
allocates and qualifies the normal LightHead resources/graphs and runs the same
CPU eligibility policy, but dispatches every runtime sample to the original
vLLM sampler on both ranks. The profile verifies both ranks emitted the
Native-only mode marker with nonempty device graphs and no device replay.
This is never a throughput/accuracy result for accelerated LightHead.
`--profile-concurrency 1` limits clients while leaving the capture sizes from
`--concurrency 1 8 16 32` unchanged, which is important when comparing prior
profiles. This is an opt-in diagnostic and changes no normal serving defaults.


Experimental startup-order ablation: `profile_decode_stages.py --late-head-init`
(or `benchmark_serving.py --tp2-late-head-init`) defers ordinary TP2 LightHead
asset, kernel, and graph initialization until the actual decoder graph capture
returns, never a `profile_only` capture. Explicit fixed KV cache bytes, device
fallback, and the supported capture ABI are required. BF16 requires
`--bf16-stock-precision`. The model graph is captured with the original sampler
and without LightHead allocations, then the normal LightHead qualification
runs. The vLLM graph-size return is preserved and extra head memory is logged
separately. Missing late qualification or CUDA graph capture fails the experiment.
No change to the default startup order; the explicit KV budget must leave
head memory available after model capture.

`profile_decode_stages.py --nccl-group-only` runs the original Stock model and
sampler, with only the dedicated TP2 NCCL group created after the real model
graph capture. It eagerly warms a small MAX reduction and all-gather on a
side stream, validates the results, and retains the group; no LightHead head
weights or conditional graphs are allocated, and no extra collectives run
during requests. Both rank markers are required. Use this diagnostic to
isolate a communicator's persistent effect on already captured model graphs.
It is deliberately not the accelerated LightHead route.


The corresponding `--nccl-graph-only` diagnostic retains tiny synthetic
graphs after real model capture: for each ordinary capture shape (1–16 and
the configured maximum), one NCCL MAX/all-gather graph with eight GPU
conditional nodes and one conditional-only graph with four nodes. True/false
replays are checked before serving; no synthetic graph replays during inference.
This approximates the persistent graph/communicator state, not the full
LightHead graph topology or workspace allocation. Both ranks must report equal,
nonzero retained graph counts; it is a Stock-only diagnostic.


`--release-initialized-stock` combines late initialization with the
initialized-Stock control, but after qualification drops LightHead-owned
head tensors, captures, samplers and workspaces, retains the CPU policy and
dedicated NCCL group, and collects unused allocator memory. It labels releases below 80% as partial (not full resource release) and logs
allocated/reserved/free memory before and after. The diagnostic also records
state-only allocator stack traces during head initialization and reports
remaining new active allocation groups in per-rank JSON. The original model graph
and sampler are kept, and accelerated dispatch is never enabled. This is a
resource-lifetime diagnostic, not a production operating mode.


Experimental `--explicit-dense-lt` on the ordinary TP2 stage profile (or
`--tp2-explicit-dense-lt` on the server benchmark) requires BF16 Stock precision
and device fallback. It uses the already qualified exact-M full cuBLASLt
descriptor with explicit workspace in local dense rescue and both replicated
device-fallback projections, avoiding ATen's per-conditional-stream workspace
allocations. Each shape and actual weight must match the original native
projection in eager and GPU conditional replay; peer copies and the actual
sampler rescue graph are independently checked too. Unqualified buckets retain
the old Torch projection. Logs identify each LT/Torch bucket and device shape.
No default, sampling predicate, global BLAS setting, or Stock arithmetic changes.


`--startup-cut collective native metadata` runs independent, retained
Stock-sampler controls for real LightHead initialization phases, after actual
vLLM graph capture. Metadata includes startup priming and GPU head metadata;
Native additionally restores and checks the full/gathered native descriptors
(including optional explicit dense-Lt qualification); Collective additionally
constructs and qualifies real local/collective/sampler graphs but stops before
replicating the peer weight and capturing device fallback graphs. Each phase
keeps the completed resources and the CPU admission check while all requests
use the original sampler. No unqualified accelerated path is exposed.
Both rank launch-stage and runtime-stock witnesses are required. Running the
collective phase first allows subsequent Native/metadata phases to reuse the
descriptor cache. The mode is fixed-KV and diagnostic-only.


Further startup cut phases `warmup`, `captured`, and `replayed` bisect the
actual CollectiveHeadGraph construction: all existing real eager warmups
without any composite graph capture; the normal conditional/NCCL capture
without replay verification; and normal capture plus forced startup replays,
respectively. These stop before the exhaustive temperature check and peer
device-fallback construction. Only the original Stock sampler runs, so
unverified captures are never used for any user request.
