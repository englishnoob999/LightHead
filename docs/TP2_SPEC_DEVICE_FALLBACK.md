# TP2 stochastic target, device-only recovery (experimental)

`--tp2-spec-device-fallback` is an opt-in FP16 EAGLE3 path. The draft remains
native greedy; the target remains stochastic and uses the existing standard
one-hot rejection algorithm. Ordinary TP2 uses its separate
`--tp2-device-fallback` flag. Unsupported configurations retain the original path.

After the unconditional local candidate gather, the compact verifier publishes
its status on GPU:
- 1: compact verification and existing small native sampler rescue succeeded.
- 2: the head packet is complete, but too many sampler rows remain uncertain;
  materialize only the original-ID candidate packet and use the native filter
  and rejection results.
- 0: head packet incomplete; execute native GEMMs for both vocabulary shards
  with the actual M (not padded Q), filter, and reject on that rank.

No conditional collective is inserted. Every rank retains one peer head shard,
and the CUDA conditional branches only run rank-local work. The scheduler
admission gate tracks replicated request metadata. No GPU-to-host decision
readback occurs on a qualified device replay. Other requests use the existing
host route. Same-state shadow deliberately reads back and forces both rescue
branches; do not time it. Per-rank exact-shape qualification tests full native
projection bits and both recovery branches. The actual-M graph contains only the two F.linear projections and packet
scatter. Dense Native filtering and rejection use a separate graph per
existing verifier bucket Q, with reusable full-width raw and FP32 scratch.
Padded rows duplicate a valid row; only actual rows write results. Startup
checks actual-M filter bits against the padded Q graph on real projection
probes and adversarial cutoff ties, as well as accept/reject and correction
tokens. Untimed shadow also compares the *actual* captured filter output.
CUDA event ordering protects serialized buffer reuse if the stream changes.

A peer shard costs approximately 1 GiB/GPU for a vocabulary of 250k and
hidden size 4096 in FP16. Actual extra allocations/reservations are logged;
native filter/rejection and graph workspace add memory. The shared graph pools and bucket-native sampler avoid retaining dense
sampler temporaries and growing Native filter caches for every actual M.
The largest bucket reserves its filter workspace first; eager reference
probes do not retain their scratch. The CUDA regression test replays
different actual shapes through the same bucket out of capture order.

Spec diagnostics now use bounded pinned host snapshots and event polling,
not blocking .tolist()/.item() on CUDA tensors. Logs are sampled lower bounds,
not final totals. The normal TP1 diagnostic transfer requires an actual output
sink and remains disabled in ordinary timed runs.

## Verification and measurement

```bash
cd /workspace
git pull --ff-only
python -m pip install -e . --no-deps
python -m unittest -v lighthead.integration.tensor_parallel.test_cuda_spec_device \
  lighthead.integration.tensor_parallel.test_speculative_diagnostics

COMMON=(--model InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 \
  --draft-model BLR2/Eagle3-Qwen3.5-9B --devices 0,1 --tp 2 --dtype half \
  --platform L40S --spec-sparse-union --tp2-spec-device-fallback)
python scripts/benchmark_serving.py "${COMMON[@]}" --spec-shadow \
  --concurrency 32 --num-prompts 32 --output-len 128 --out runs/tp2_spec_device_shadow
cat runs/tp2_spec_device_shadow/shadow_accuracy.json

# After PASS. Reuse stock only with identical server/client scheduling config.
python scripts/benchmark_serving.py "${COMMON[@]}" \
  --reuse-stock runs/server_night/qwen35_9b_spec_tp2/attempt-001 \
  --out runs/tp2_spec_device_bench
```

The shadow outcome requires at least one forced full-head and one forced
valid-packet recovery, zero same-state mismatched steps, and device replays.
The timed manifest records common qualified shapes, replay evidence and
sampled GPU route counters. It is still possible for unqualified shapes or
unsupported parameters to use the old host decision route; inspect replay
coverage, rather than inferring every row was accelerated.

## Paired GPU-only stage profiling

With the same spec device options, add `--spec-shadow --tp2-spec-device-profile`.
This untimed audit uses the device-only graph plus native shadow comparison on
the same hidden states. `profile.log` contains per-rank aggregate event spans
by capture Q, verifier status and forced/non-forced route. For normal runtime
compare `status=1 forced=0`. Local candidate graph events split coarse, seed,
initial bounds, refinement, validation, direct, union and local dense repair.
The paired stock head and rejection are timed separately; host shadow
readback and the input clone for native rejection are excluded.

## Global threshold for high-M TP2 Spec

Default on for the optimized row-local capture shapes Q>=16. Use
`--no-tp2-spec-global-cutoff` to reproduce the former local threshold.
Both ranks first compute their safe seed Kth lower bounds; an unconditional
dedicated NCCL MAX shares the stronger lower bound for each sampling row
before initial screening. Failed/disabled/padded rows contribute -infinity.
A locally disabled rank replays the same graph with effective screen rows=0
and sends a sentinel, avoiding collective-order divergence.

For any row L=max(L0,L1) is a lower bound on the true global Kth logit.
The actual request K is <= the configured packet K, so L is safe for all
admitted requests. Any nonseed with upper < L cannot belong to the global
top-K. Every seed remains in the candidate list (at least K per rank).
Taking the local top-K **of the survivors**, preserving all ties, cannot
drop a global top-K member. Thus the existing packet ABI and global compact
rejection sampler stay unchanged. Startup qualifies full-vocabulary support
and filtering, padding, and one-rank forced bypass. The original local
graph remains a startup fallback if the global candidate route fails
qualification.

Run `torchrun --standalone --nproc-per-node=2 -m lighthead.integration.tensor_parallel.speculative_global_smoke`
for a small captured-collective regression. The same-state profile also
reports local/shared cutoffs, raised fraction, and cutoff sharing GPU span.
