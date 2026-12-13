# TP2 integrated evaluation

This full source snapshot includes all six TP2 strategies and the TP1 code.
It is not a Docker image or a checkpoint bundle. Use the previously working
vLLM 0.34.0/Humming/PyTorch CUDA environment. No network access is needed for
startup if that image and the required model files are already cached.

## Container (host shell)

Stop any old benchmark containers that occupy the selected GPUs first.
Choose the original HF cache host directory (inspect the old container mount
if unsure); its container destination is `/root/.cache/huggingface`.

```bash
export HF_CACHE_DIR="${HF_CACHE_DIR:-$HOME/.cache/huggingface}"
export HF_HUB_OFFLINE=1 LIGHTHEAD_HF_LOCAL_ONLY=1 LIGHTHEAD_PULL_POLICY=never
# If the original container used a different image, set VLLM_IMAGE to it.
docker compose up -d --wait
docker compose exec lighthead bash
```

## In container: prerequisites and smoke

Read `lighthead/integration/tensor_parallel/PROOF.md` and the proof documents
under `docs/` before opting in to the RN assumptions.

```bash
export CUDA_VISIBLE_DEVICES=0,1
export HF_HUB_OFFLINE=1 LIGHTHEAD_HF_LOCAL_ONLY=1 LIGHTHEAD_ACCEPT_RN_ASSUMPTIONS=1
export MODEL_ID=JunHowie/Qwen3-8B-GPTQ-Int4
export MODEL="$(python3 -m lighthead.data.model_cache "$MODEL_ID" --local-only)"
python3 -m lighthead gpu-info --tensor-parallel-size 2 --require-conditional
python3 -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m lighthead.integration.tensor_parallel.representative_smoke --batch-sizes 1 2 3 4 8 16
python3 -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m lighthead.integration.tensor_parallel.graph_smoke --batch-sizes 1 2 4 8 16
```

Run the actual model smoke first. The synthetic test is not a model-specific
certificate. Keep the same model, temperature, top-k, top-p, and Marlin
backend for paired comparisons.

```bash
bash scripts/evaluate.sh "$MODEL" runs/rep_smoke --tp 2 --tp-strategy representative \
  --target e2e --metric all --method stock lighthead --batch-sizes 1 \
  --waves 1 --input-len 128 --output-len 64 --tp-capacity 256 --seed 1270000
```

## Fixed C=1: isolate synchronization improvements

All strategies below have the same one-request workload. Use a separate run
root per strategy. Compare the speed row to its own Stock row; audit timing
is not performance. Run graph_smoke before single_gather_graph.

```bash
for strategy in distributed_refinement local_topk single_gather single_gather_graph representative; do
  bash scripts/evaluate.sh "$MODEL" "runs/fixed_${strategy}" \
    --tp 2 --tp-strategy "$strategy" --target e2e --metric all \
    --method stock lighthead --batch-sizes 1 --waves 4 --input-len 128 \
    --output-len 512 --tp-capacity 256 --seed 1270000 || break
done
python3 scripts/report_tp2.py runs/fixed_*
```

Optional `rank0_refinement` comparison needs extra FP16 weights and metadata
on rank 0; not necessary for the primary distributed comparison.

## Matched dynamic M: representative versus single_gather

Both use every exact M=1..C and the same staggered lengths. No GEMM padding.
Start with C=4, then sweep C=1,2,4,8,16. For example C=4 at output-len 512
uses 128/256/384/512 tokens per request, not 512 tokens for all requests.
This tests shrinking batches; it is not a streaming online arrival benchmark.
C=16 has a bigger CUDA Graph memory footprint. Monitor memory and use the same
capacity and memory options for both strategies.

```bash
for strategy in representative single_gather; do
  bash scripts/evaluate.sh "$MODEL" "runs/dynamic_${strategy}" \
    --tp 2 --tp-strategy "$strategy" --tp-staggered --target e2e --metric all \
    --method stock lighthead --batch-sizes 1 2 4 8 16 --waves 4 \
    --input-len 128 --output-len 512 --tp-capacity 1024 --seed 1270000 || break
done
python3 scripts/report_tp2.py runs/dynamic_*
```

The `single_gather_graph` strategy remains fixed-M per process; do not use
`--tp-staggered` with it. Equal-length C>1 measurements are not directly
comparable to staggered measurements. Both audit and speed runs must have
matching strategy, shapes, workload and native evidence. `--metric all`
handles this automatically. `--metric speed` alone requires existing matching
audit evidence. Existing completed evaluations may use `--resume`; move an
incomplete result directory aside before retrying. Do not delete model cache.

## Interpreting results

- Audit: every configured M must have at least 16 audited calls and successful
  certified sparse paths; `audit_bad=0` is mandatory. Compare both ranks' FP16
  bits, containment, filter and token checks. Qualification is conditional on
  arithmetic assumptions, not a general proof for all GPU implementations.
- Generation: `matching_token_positions`, `exact_sequences` vs separate
  Stock generation. C=1 mismatch revokes the evidence. For C>1, same-state
  audit is separate from cross-run output equality; investigate divergences.
- Speed: `tok_s` and ratio to paired Stock, per-wave `waves.csv`, global fast
  and fallback counts, per-M audit coverage, graph placement and additional
  memory. Speed counters are periodic snapshots and include warmup; not
  exact timed-only counts. No TP2 standalone head or TPOT/TTFT measurement
  is implemented in this offline harness.
- Report: `python3 -m lighthead results runs/<name>` and
  `python3 scripts/report_tp2.py runs/<name>`; `comparison.csv`, `rank*.json`,
  and `worker.log` under the per-concurrency result directory provide detail.

The package was tested on CPU, including two-process Gloo transport. CUDA,
Triton, Humming, cuBLASLt, NCCL, and E2E performance must be checked on target
GPUs. The integrated code has not been hardware-validated.
