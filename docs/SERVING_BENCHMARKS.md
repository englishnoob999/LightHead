# HTTP serving diagnostics

The canonical [benchmark results and measurement method](BENCHMARKS.md)
use the five-model paired HTTP matrix. The tools below are optional
diagnostics, not sources of timed throughput claims. Keep all graph shadows,
coverage audits and timing instrumentation separate from measured runs.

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


### Native MTP verification

The current matrix uses Native greedy MTP drafts for Qwen3.8 (FP16/INT5)
and Qwen4 (BF16/INT7), two speculative tokens. See [BENCHMARKS.md](BENCHMARKS.md)
for model-specific serving flags. Use `--spec-shadow` with a fresh output
directory for an untimed same-state target comparison; no MTP draft
acceleration is claimed. The timed matrix can explicitly skip the audit,
but a skipped or failed audit is not exactness evidence.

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
