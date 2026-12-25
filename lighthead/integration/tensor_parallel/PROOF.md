# Tensor parallel conditional correctness contract

This document records historical communication strategy contracts. Ordinary TP2
now uses full-gather collective graphs; the alternate communication strategies
and old E2E evaluation harness have been retired.
See [current TP2 runtime defaults and experiments](../../../docs/research/TP2.md)
for the ordinary query-local paths and relaxed packet policy. The sections
below retain their original numerical assumptions and strategy names.

Inherits LightHead directed bounds and compact sampler assumptions. Native cuBLASLt descriptor transfer and identical kernel qualification are finite empirical evidence in `qualified` mode, not a proof of opaque vendor arithmetic. `interval` additionally applies existing rounding-cell verification to retained candidates. No new empirical numerical margin is introduced. TP2 stock (same local weight shape, actual gathered logits, original runner sampler) is the reference. Model contract permits untied Qwen3 Dense, Qwen3 MoE, and Llama, FP16, TP2 PP1, unpadded real shard geometry; only approximate Humming weights may be padded. No TP1 asset, tuning or audit cache is reused.

For each rank r, the kth largest seed lower bound is no greater than the kth true local logit. Every omitted true logit is strictly below that local kth value, including all exact ties at the cutoff in the retained set. It follows that every global logit at least as large as the global kth belongs to the union of the two rank candidate sets: otherwise there are at least k strictly greater values on its own rank. Local candidate overflow or invalid state never truncates and commits: both ranks run original full projection and sampler instead. All transmitted finite values are the FP16 result of qualified native rescoring, under inherited arithmetic assumptions.

Each rank sends a fixed shape `(M, C+1)` int64 tensor. Column 0 is a per-row status bit. A payload is `(global_id << 16) | binary16_bits`; the only padding is global vocabulary size with negative infinity. Unpack checks both status flags, shard ownership, finite valid values and exact sentinel; duplicates and insufficient support are rejected by existing `certify_rows`. Sign of zero and subnormal FP16 representations are not intentionally changed. Combined compact sampler capacity `2*C <= 4096`. Same native temperature kernel and exhaustive binary16 order check inherited from the single-device implementation; global IDs, per-request original seed and absolute position are preserved. `certify_rows`/`sample_rows` and the native candidate fallback code of the single-device sampler are reused. No local Top-p is applied. Only certified compact route 0 uses compact sampling without dense scatter/filter. Route 1 scatters candidates into original full-width FP32 buffer and uses original Native filter and Gumbel. If Top-p splits equal values (route 2), local head/packet failed (3), or malformed compact data (4), both ranks perform actual full stock projection and original sampler. This preserves original sort/tie semantics under the same arithmetic assumptions as the single-device sampler. No cross-rank collective occurs inside a GPU-conditional node.

Every live eligible step performs eligibility + shared M/cap agreement before compact AllGather, then collective decision on fallback and route. Both ranks participate in the same order. Any vote disagreement forces the common Stock fallback and is an audit error. Both ranks run the sampler on identical gathered candidates with same request metadata; audit independently checks actual rank-local projection against actual global shard, intervals, seed, threshold, list, retained bits, local mask completeness, global containment, filtered FP32 bits, token and route agreement. It is not a proof of all possible native/vendor execution or continuous-batching invariance. C1 across-process sequence equality is additionally required by the E2E driver; for C>1 exact same-state per-step audit is the gate. Audit must observe a certified compact route on each requested M before speed is permitted. Speed restores rank-specific native qualification and rechecks at startup. Evidence is tied to each rank's weights, asset, plan, source, device and software. No CUDA/NCCL execution was available in the authoring environment.

This release uses default Humming heuristics and a common fixed requested capacity. No offline TP2 tuning search is integrated. The default 1024 is a conservative starting parameter, not an optimum. A same-input validation error or C1 sequence mismatch revokes evidence; TP2-specific MoE cross-run trace gate is not implemented. All CUDA/NCCL execution remains untested in the authoring environment.

## Rank-zero refinement strategy

`--tp-strategy rank0_refinement` partitions only the
Humming INT5 projection. Each rank captures its own INT5 projection, then
AllGather concatenates real (unpadded) FP16 approximate logits in vocabulary
order. Rank zero retains both original FP16 shards, each shard's channel
permutation, residual planes and outward-rounded bound metadata. It performs
both local-shard candidate selection/refinement/native rescoring graphs and
one global compact sampler; rank one does not execute those graphs. The
local-shard geometry and local-top-k containment argument above remain
unchanged. This is not a single global candidate bound kernel. The full-width
approximate AllGather intentionally reuses the verified collective API, so
rank one also receives the approximate logits but does not process them.
Rank zero broadcasts the sampler route, number of successful shards, and token
IDs. On a failed certificate, both ranks run the original full projection
and rank zero runs the original native sampler; on ineligible steps the
original runner is used unchanged. Validation additionally runs the reference
sampler on rank one to check same-state token equivalence.

The remote shard on rank zero is read from the exact same local checkpoint,
checked against the rank asset manifest and actual rank-one weight digest
(the latter checked on rank one). Because approximate weights are built
independently, transformed Humming parameter bytes, layer configuration and
permutation are hashed; rank one broadcasts its digest and both ranks reject
any mismatch against the remote shard's certificate on rank zero. Speed mode
also checks payload digests against the validation record. On rank zero each
native capacity is qualified against a same-shard FP16 reference; during
validation both are checked against the actual vLLM TP2 reference shards,
including seed bits, intervals, retained bits, containment and original sampler
output. The qualified policy remains an empirical native-kernel contract, not
an unconditional proof. Evidence is separate per strategy and both rank asset
hashes are bound via the manifest. Failure invalidates the evidence. Rank zero
requires extra memory for the remote FP16 shard and residual metadata; rank
one releases its extra refinement data after initialization. The original
`distributed_refinement` strategy is available for comparison.

For Qwen3-8B, the approximate AllGather logical output is M*151936*2 bytes,
not M*151936*5/8 bytes (INT5 is the weight representation). Control broadcast
uses (M+2)*8 bytes. These are tensor sizes, not measured link traffic or
latency. No claim of speedup is made. CUDA/NCCL execution of the new path
remains untested.

## Local Top-k strategy (default)

Each rank uses the same certified local candidate/refinement/rescore graph as
`distributed_refinement`. Its full candidate set includes every FP16 logit
at or above the local kth value, under the inherited conditional guarantees.
One fused Triton wire kernel ranks the already-rescored binary16 values and
emits K pairs, preserving original FP16 bits and global IDs. Signed zero is
canonicalized only in ordering, so a zero cutoff tie is not silently split.
If a local kth and (k+1)th value are equal, a K-slot packet cannot represent
all native cutoff ties; reject that row (the entire batch uses Stock). If
there are exactly K valid candidates, no boundary tie can have been omitted
by the certified local mask. Internal ties wholly within the K entries are
retained and the existing sampler handles the top-p split-tie condition.
Malformed or insufficient rows and a failed local head also reject the wire.

For each accepted row every omitted value is strictly below the local kth;
there are at least K strictly greater values on its own shard, hence it cannot
be >= the global kth. The union of the K-slot packets therefore contains the
entire native global top-k support, including ties that span the two shards.
Positive temperature with the inherited strict-order qualification preserves
this argument. No local top-p or independent RNG is used. Both ranks sample
with the original global IDs, seeds and positions; no token broadcast on the
normal path. Eligibility and fallback voting remain collective host-visible
safety gates; this is NOT a single communication-inclusive CUDA Graph.

Audit checks the full pre-wire mask, seed, bounds and FP16 rescored values,
then independently checks transmitted bits, per-row wire count and local and
global containment and native filter/token equality. Strategy/source hashes
invalidate old qualification records. `--tp-capacity` still controls native
rescore allocation; it does not cap work at K exact dot products. Logical
AllGather output is 2*M*(K+1)*8 bytes, 336 bytes for M=1,K=20, not including
control collectives. CUDA/NCCL performance and fused Triton compilation must
be validated on the target GPU.

## Single-gather strategy (experimental default)

`--tp-strategy single_gather` retains the Local Top-k head and fixed K-slot
wire. It removes the two per-step voting All-Reduces from the timed sparse
path. Every rank sends a fixed `(max(M), K+4)` int64 packet even when local
eligibility fails. Each active row contains the old status and K bit-exact
pairs followed by active M, the original int64 seed and absolute position.
Inactive rows are zero. An entirely zero packet requests Stock bypass. Fixed
geometry is independent of rank-local eligibility. A fused metadata kernel
reads original request mapping and position indices; a fused decode kernel
compares both ranks' active M, seeds and positions before accepting data.
If either rank is ineligible or metadata differs, the original runner is used
on both ranks. A failed local candidate/status or malformed wire requests
full Stock projection and sampler. The original scheduler/TP runner must
invoke the hook on both ranks in the same order and preserve replicated
request row identity. This does not support arbitrary divergent schedulers.

The compact certificate and Gumbel kernels see identical gathered bytes and
use identical request metadata (from the packet). Both ranks commit only
route 0. An inconclusive compact top-p certificate uses full Stock instead of
rank-local candidate-native filtering, so no rank-dependent native filter
route is used for the common decision. A startup collective compares GPU
name/architecture/SM count, software versions, sampler configuration and
packet geometry. Speed assumes deterministic identical execution of the
compact certificate on matching GPUs; audit additionally exchanges actual
routes and tokens before any fallback and rejects disagreements, then runs
all previous dense-reference checks. These finite checks are not a proof
that arbitrary GPU/library failures cannot cause a rank divergence.
Heterogeneous GPU pairs must use the voted `local_topk` strategy.

One normal sparse speed step uses one All-Gather and one blocking 4-int32
readback (shared readiness, sampler route, local route, union count). The
readback also feeds diagnostics, eliminating periodic GPU counter reads in
this strategy. There is no collective inside a CUDA conditional node, no
Token Broadcast and no rank-local eligibility/fallback voting in speed mode.
The actual full Stock fallback still uses its own projection communication.
Audit has additional diagnostic collectives and host reads, and startup
qualification is not included in the count. The two local CUDA Graphs remain
separate; communication-inclusive graph capture and zero-host-sync fallback
are explicitly not implemented. Tensor-parallel Transformer collectives are
unchanged. At M=1, K=20 the logical gathered output is 384 bytes (336 bytes
for the voted local-topk format), excluding link protocol overhead. The new
packet slightly increases the payload to save collective round trips.

CPU tests cover fixed-shape bypass consensus for all M=0,1,2,4,8,16 pairs,
metadata mismatch, signed int64 round-trip, and unchanged payload bits. The
GPU smoke test exercises the new metadata/decision kernels and graph sampler
against the original native sampler (including forced rejection). CUDA,
NCCL and E2E performance remain unverified in the authoring environment.
The single-gather strategy has independent qualification evidence and does
not reuse previous local-topk evidence. If it fails validation, compare with
`--tp-strategy local_topk` without disabling checks.


## Single-gather collective CUDA Graph (experimental)

`single_gather_graph` is an explicit opt-in; the prior single-gather strategy
is unchanged by default. It uses the identical local certificate, fixed
K-slot wire and shared deterministic compact sampler. New code affects launch
and buffer layout, not the mathematical interval or sampling acceptance rule.
The inherited RN, native qualification and replicated scheduler/row identity
assumptions still apply. Identical GPU/compact arithmetic contracts are required.

Exactly one configured M per worker is required (the ordinary evaluation loop
launches one worker per C). Each rank captures a matching graph once. In a live
hook invocation, even if the local step is unsupported or its M differs, the
same graph is replayed. Its enable flag is false in that case; it emits an
all-zero packet and the original distributed runner is used on both ranks.
For simplicity the local search still runs on initialized/stale static buffers
on bypass; final selected rescoring is disabled. The original vLLM graph
capture path still calls the original runner on both ranks. Arbitrarily
mismatched TP scheduler/runner invocations remain unsupported.

The graph contains a local conditional rescore, then metadata packing, one
unconditional `dist.all_gather_into_tensor` on a dedicated two-rank NCCL
process group, rank-major decoding, temperature, compact certificate, Gumbel
sampling, and decision packing. NCCL is never placed inside a rank-dependent
conditional node. There is no rank-major-to-row-major copy on the speed path;
for detailed audit only, the received bytes are converted to the previous
layout. Rank0/1 payloads are separated by M*(K+4) int64 slots, not by K+4.
Disabled wire rows contain no valid active-M header and cannot pass the decoder.

Both ranks wait for the captured operation sequence before a single 4-int32
blocking host readback. A nonzero sampler route or a false ready predicate
calls the existing Stock fallback outside capture. Normal speed has no
additional head All-Reduce or Token Broadcast. Staging dynamic input addresses
and cloning the returned token remain outside capture. This is **not** a
zero-host-sync graph, and does not capture the Transformer or distributed
Stock fallback into the new Head graph. Warmup and startup checks are untimed.
A dedicated process group is used so captured head work does not share the
vLLM Stock communicator. Incompatible GPU/NCCL/PyTorch conditional capture
stacks fail rather than silently switching implementation.

Startup replays the real graph with both ranks disabled, one rank disabled,
one rank forced to fail and both ranks forced to fail. The two-GPU synthetic
smoke additionally checks accepted replay, changing input and request
permutation, metadata mismatch, recovered replay and exact Native output.
Live audit separately checks actual model head and sampler equivalence with
additional rank votes and dense reference. Speed is gated by source/strategy/
rank/native evidence including NCCL version and environment. These tests
are not a universal proof of deterministic execution on arbitrary GPU or
library failures. CUDA/NCCL smoke and real-model GPU qualification have not
been executed in the CPU-only authoring environment.


## Representative sampling with continuous M

`representative` is a separate opt-in path. Both TP ranks independently run
an exact-M local graph with the inherited certified candidate/rescore and
Local Top-k contract. No new approximation or FP16 GEMM padding is used.
The configured M bank is every integer from 1 to C (maximum 16 under the
existing scheduler policy). Each shape is separately Native-qualified and
must pass the existing per-shape audit coverage checks. The rank-zero
sampler bank is the only global sampler bank. Sampling uses rank zero's
actual vLLM RNG seeds and positions and original global vocabulary IDs.
The reference contract assumes ordinary vLLM TP replication of request row
order and scheduler state, without batch-sharded sampling. Audit compares
root's token to the real Native sampler on BOTH ranks, not just the root.
On speed, the non-representative rank does not execute a global sampler.

Every invocation outside vLLM's capture bypass sends an identically sized
int64 Gather packet `[active_M, local_status_and_pairs ...]` with zero padding
up to C. The root accepts only if both headers equal its actual M. With
both headers accepted, the existing global certificate checks shard status,
logits and token IDs. The root writes `[active_M, route, token IDs ...]` on
GPU and broadcasts it before either rank chooses a branch on the host.
No independent per-rank sampler/fallback vote or seed/position transmission
is needed. An invalid header yields common Stock-runner bypass. A failed
certificate triggers the original full distributed projection, root-only
Native sampling, and an additional token broadcast. The normal fast path
has two communication operations (Gather + Broadcast), and one blocking
host read of the two int64 decision fields. Periodic diagnostic snapshots
can cause additional host synchronization. Communication itself is eager,
not captured inside a local CUDA Graph. The root and peer execute only the
local shape they need; no collective is nested in a conditional node.

Existing per-shard interval and FP16 value audits, packet containment and
retained-value checks run on both ranks; root additionally compares its
filtered values with Native, both compare final token IDs. Audit broadcasts
the compact packet for peer verification only. A failure invalidates speed
evidence. No claim of unconditional exactness beyond the inherited RN and
qualified Native-kernel contracts is made. Request row order replication is
an engine invariant, not newly proven by the transport. Actual NCCL/GPU and
vLLM behavior must be validated on target hardware.

At K=20,C=1 the remote gather input is 8*(1+1*(K+1))=176 bytes,
root's complete logical gather result is 352 bytes, decision/token broadcast
is 24 bytes. At C>1 these buffers remain fixed at C even if actual M<C.
Staggered workload lengths are floor((j+1)*output_len/C), at least 1; both
Stock and experimental paths use exactly those lengths. Actual speed is
measured with the usual token count / elapsed time, not max_length*C.
The audit coverage gate is deliberately unchanged: insufficient per-M
coverage fails the job rather than silently enabling an unvalidated graph.


## Full and tie-preserving support wire

The new full wire is exactly the certified local candidate set (including
padding); it does not discard any candidate. The support wire sends all
valid local FP16 values >= the local kth value, including every cutoff tie.
Under the inherited certificate, the full local support is present before
packing. If a value is discarded, there are at least K values strictly
larger on that shard. It cannot belong to the global top-k support. Thus
union containment remains valid, including equality across shards, under the
same temperature monotonicity qualification. Signed zeros compare equal in
sorting, but their original bits are kept. If support count exceeds wire
capacity or the row is malformed, status is false and all ranks fall back.
The sync decoder allows only `(global_vocab_size, -inf)` sentinel padding,
requires at least K valid entries per shard, and retains the existing duplicate,
finite, top-p and native-sampling checks. No new heuristic error margin.

For the full wire at cap=256, M=1 the logical gathered tensor is
16*(256+4)=4160 bytes; support W=32 gives 576 bytes. This is not measured
link traffic. Both have one unconditional collective in the composite graph,
with no extra normal-path eligibility/vote AllReduce. The single host
readback remains. In audit, compare original and transmitted candidate
values, local/global support, filtered values and Native token decisions;
also record exact local support cardinalities and reason counters.

New composite multi-M mode: build exact-M captures in ascending order on
both ranks, share a dedicated communicator, replay serially. Graph dispatch
is a function of replicated scheduler M and the common configured bank,
not local eligibility. Unsupported M uses the smallest graph with disabled
header. Audit explicitly votes on dispatch before replay, and the inherited
per-shape audit gate is required for speed. Speed does not vote: identical
scheduler state/order is a required engine contract, not an unconditional
proof against arbitrary rank divergence. If that contract cannot be assumed,
use the new eager `full_gather`/`support_gather` fixed-maximum-M wire instead.
The new capture variants have not been GPU-tested in the authoring runtime.

## Timing hygiene

No worker JSON snapshot or extra GPU counter read is performed in normal
measured decode steps. `LLM.collective_rpc` invokes the named method installed via `worker_extension_cls` (no pickled function or insecure serialization required) and flushes both workers after the
warmup (reset) and after each timed wave. CPU and GPU statistics are reset
without changing qualifications or graph buffers. Audit mismatch still
persists the mismatch and raises immediately. The worker must acknowledge
its mode and rank; if the RPC API is unavailable the benchmark fails rather
than substituting stale diagnostics. Old runs can include warmup and lagging
snapshots; remeasure all control strategies with the new harness.

## EAGLE3 TP2 greedy draft winner packet

The draft has its own LM head and (possibly nonmonotone) injective mapping
from draft vocabulary to target token IDs. The only consumer replaced is the
greedy `sample_draft` call in real `propose`; target rejection sampling
and its temperatures, top-k/top-p and RNG are unchanged.

Native compact is the default: use the original actual-M local FP16
projection followed by the exact mapped winner reduction and packet merge.
The optional certified mode below is an explicit experimental ablation.

For each shard, each surviving candidate carries a conservative interval
containing the FP16 native score under the inherited RN/accumulation
contract. The seed and terminal list is checked for completeness, finite
ordered bounds and unique mapped IDs. A point-valued candidate is emitted
only when every rival upper endpoint is smaller, or equal with a larger
mapped ID. Directed dot rescore intersects the previous bounds before
the same certificate. Shared MAX of the shard-local seed lower bounds is
a safe global top-1 lower bound: every pruned nonseed is strictly below
that bound, and thus strictly below a surviving global maximum. A rank
need not emit its original *local* maximum after global pruning; the
global maximum and all possible global ties remain in the union.

An unresolved row causes only a local conditional native projection with
the original physical shard width and actual M, not a cross-rank or padded
GEMM. No score is estimated in this fallback. The native winner reduction
maps IDs before resolving ties and matches the installed greedy argmax's
NaN/-inf convention (witnessed at startup). Each rank then sends one
64-bit word per real row (mapped ID and raw FP16 score). The merge takes
the larger score and the lower target ID on equality. There is no
host readback or conditional NCCL in the timed draft path. Startup
same-state checks include forced native fallback at every actual M.
The experimental shadow compares the installed native draft consumer on
real states and records actual certified/native-compact replay separately.
As elsewhere, empirical startup probes and shadow matches validate the
installed implementation, not the unrestricted accumulation contract.
