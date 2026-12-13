# TP2 improvement and diagnosis

Base: LightHead-complete (all six old strategies). New modes:

| strategy | wire | collective capture | dynamic M with --tp-staggered |
|---|---|---|---|
| full_gather_graph | full certified candidate set | one exact-M graph | yes, replicated scheduler contract |
| support_gather_graph | local kth support incl. ties | one exact-M graph | yes, replicated scheduler contract |
| full_gather | full certified candidate set | eager gather | yes, fixed maximum-M wire |
| support_gather | local kth support incl. ties | eager gather | yes, fixed maximum-M wire |

No change to Humming INT5 or Native FP16 proof assumptions. Original strategies
remain available. `single_gather` remains the default for compatibility.

The measured old local_topk family had ~7.6% fallback vs ~0.24% with full
wire. The cause must be confirmed by audit reason counters; cutoff ties are
one plausible cause. New support mode preserves all cutoff ties until its
wire overflows. Full mode removes truncation and the local sort entirely.
The revised benchmark also removes periodic JSON serialization from the
measured waves. Re-measure the legacy graph strategy in this new harness.

## Commands (inside existing TP2 container)

```bash
export LIGHTHEAD_ACCEPT_RN_ASSUMPTIONS=1
export HF_HUB_OFFLINE=1 LIGHTHEAD_HF_LOCAL_ONLY=1
export MODEL="$(python3 -m lighthead.data.model_cache JunHowie/Qwen3-8B-GPTQ-Int4 --local-only)"
python3 -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m lighthead.integration.tensor_parallel.adaptive_graph_smoke \
  --batch-sizes 1 2 3 4 8 16 --candidate-capacity 256 --wire-capacity 32
```

Reuse existing rank assets if their manifest and checkpoint digests match,
or build once and share between jobs:

```bash
export ASSET=runs/tp2_qwen3_rank_assets
if [ ! -f "$ASSET/manifest.json" ]; then
  python3 -m lighthead.integration.tensor_parallel.prepare \
    --model "$MODEL" --out "$ASSET"
fi
```

Initial E2E and fair fixed-M comparison:

```bash
bash scripts/evaluate.sh "$MODEL" runs/adaptive_smoke --tp 2 \
  --tp-strategy full_gather_graph --asset "$ASSET" --target e2e --metric all \
  --method stock lighthead --batch-sizes 1 --waves 1 --output-len 64 \
  --tp-capacity 256 --assume-rn
for strategy in single_gather_graph full_gather_graph support_gather_graph distributed_refinement; do
  bash scripts/evaluate.sh "$MODEL" "runs/improved_${strategy}" --tp 2 \
    --tp-strategy "$strategy" --asset "$ASSET" --target e2e --metric all \
    --method stock lighthead --batch-sizes 1 --waves 4 --input-len 128 \
    --output-len 512 --seed 1270000 --tp-capacity 256 --tp-wire-capacity 32 \
    --assume-rn || break
done
python3 scripts/report_tp2.py runs/improved_*
```

Profile separately (not a throughput comparison):

```bash
bash scripts/evaluate.sh "$MODEL" runs/profile_full_graph --tp 2 \
  --tp-strategy full_gather_graph --tp-profile --asset "$ASSET" \
  --target e2e --metric all --method stock lighthead --batch-sizes 1 \
  --waves 2 --output-len 256 --tp-capacity 256 --assume-rn
python3 scripts/report_tp2.py runs/profile_full_graph
```

`readback_wait_host` includes GPU work still in flight, not just CPU sync
 overhead; `graph_gpu` measures GPU span inside the composite capture.
`stock_runner_gpu` includes the entire Stock sample runner, while the graph
span excludes input staging and final runner output construction. Do not
subtract blindly. Fallback spans are separately reported. Profile events
and explicit synchronization perturb performance. No GPU here to validate
external event nodes or NCCL multi-capture; start with the smoke.

Dynamic M test (C=4 before C=8/16):

```bash
bash scripts/evaluate.sh "$MODEL" runs/dynamic_full_graph --tp 2 \
  --tp-strategy full_gather_graph --tp-staggered --asset "$ASSET" \
  --target e2e --metric all --method stock lighthead --batch-sizes 4 \
  --waves 4 --output-len 512 --tp-capacity 512 --assume-rn
python3 scripts/report_tp2.py runs/dynamic_full_graph
```

`full_gather` is the safe alternative for dynamic dispatch without multiple
NCCL graph captures. The multi-M graph fast path relies on replicated
scheduler state; a divergent scheduler in speed could launch mismatched
collectives, so audit checks dispatch and no claim of arbitrary worker
fault tolerance is made. The staggered benchmark decreases M; it is not a
full online arrival workload. CUDA graph memory increases with shape bank.

After picking the fastest wire, tune the Native rescore capacity and residual
CTA count (one parameter at a time). For example `--tp-capacity 128` at M1,
then `--ctas 256`, `512`, `1024`. Every new geometry is freshly qualified.
Don't reuse evidence across strategy/source/shape changes. Normal speed
counters now cover measured waves only; audit must have zero errors and
sufficient per-M certified coverage. C1 paired sequences must match exactly;
for C>1 per-step same-hidden-state audit is authoritative and paired sequence
agreement is reported (native batching can change hidden-state trajectories).
