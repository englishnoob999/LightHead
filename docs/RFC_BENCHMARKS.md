# LightHead RFC benchmark log (L40S / DGX Spark)

Snapshot: 2026-12-22 JST. Source: supplied aggregate CSV/Markdown output (36 measured model/TP/concurrency combinations). This is a working record, not yet a publication claim. Historical checkpoint revisions are recorded below.

## Hardware and experiment settings

| Platform | Hardware | TP | Status |
|---|---|---|---|
| L40S server | NVIDIA L40S × 2, 48 GB VRAM per GPU | 1, 2 | Measured below |
| DGX Spark | NVIDIA GB10, single GPU, unified memory | 1 | Planned; no results yet |

- Stock: vLLM without Qrita, same model and sampling settings as LightHead; stock and speed each run twice. Gains below use ratio of the two mean throughputs, not the mean of ratios against stock1.
- C = concurrency (1, 16, 32, 64); input 1024 tokens; output 128 tokens; max model length 2048; fixed output length; temperature 0.6; top-k 20; top-p 0.95.
- `VLLM_ENABLE_V1_MULTIPROCESSING=0`; `--linear-backend auto`; performance mode; TP2 native seed + direct_fused_global + query fallback. Qwen3.5/3.6 coarse INT5, Qwen3.8/Gemma4 coarse INT7. Body quantization and coarse head bit width are different.
- vLLM, torch, CUDA, driver, actual selected linear/MoE backend, exact commit and GPU topology were not included in the attached results. Capture them alongside the next run; do not infer exact software versions from the table.

## Checkpoints

| Model | Architecture | HF checkpoint | Snapshot revision observed |
|---|---|---|---|
| Gemma4 E4B INT4 | Dense | google/gemma-4-E4B-it-qat-w4a16-ct | 6cd26aaa2357fb2bad8c51699a7558a4d1a965bb |
| Qwen3.5-9B INT4 | Dense | InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 | 7c547e676b704a12ae979d8bc0458fbaf9ddae1f |
| Qwen3.8-27B INT4 | Dense | RedHatAI/Qwen3.8-27B-INT4 | 23af0959d2c3a48290e57392f450dfcdce98246f |
| Gemma4-26B-A4B FP8 | MoE | RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic | 24225d6fc3613bb4367d1b48953d2c35722c9135 |
| Qwen3.6-35B-A3B INT4 | MoE | QuantTrio/Qwen3.6-35B-A3B-AWQ | 119886a1072372348f73ef0df2d801cdcc0f455b |
| Gemma4-26B-A4B INT4 | MoE | InfiniCloud/gemma-4-26B-A4B-it-GPTQ-INT4-G64 | Pending |

Gemma4 E4B is the official QAT W4A16 checkpoint. The 26B FP8 row is a separate earlier experiment, not a substitute for the intended 26B INT4 row.

## L40S throughput gain

| Model | Type | TP | C1 | C16 | C32 | C64 |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.5-9B INT4 | Dense | 1 | +15.27% | +16.51% | +17.03% | +20.19% |
| Qwen3.5-9B INT4 | Dense | 2 | +6.07% | +11.80% | +19.80% | +30.87% |
| Qwen3.8-27B INT4 | Dense | 1 | +7.91% | +3.67% | +2.66% | +3.88% * |
| Qwen3.8-27B INT4 | Dense | 2 | +2.22% | +4.07% | +7.22% | -4.57% † |
| Gemma4 E4B INT4 | Dense | 1 | +11.80% | +11.47% | +14.68% | +23.11% |
| Gemma4 E4B INT4 | Dense | 2 | +0.14% | +9.09% | +21.06% | +41.40% |
| Qwen3.6-35B-A3B INT4 | MoE | 1 | +9.04% | +9.11% | +11.12% | +14.54% |
| Qwen3.6-35B-A3B INT4 | MoE | 2 | -6.91% | +3.81% | +12.15% | +23.23% |
| Gemma4-26B-A4B FP8 | MoE | 2 | -0.38% | +5.54% | +11.61% | +22.80% |
| Gemma4-26B-A4B INT4 | MoE | 1 | — | — | — | — |
| Gemma4-26B-A4B INT4 | MoE | 2 | — | — | — | — |

\* Incomplete fast-path coverage. † No LightHead attempts; not an accelerated comparison. — Not measured in the supplied attachment.

## L40S detailed results

| Model | Type | TP | C | Stock tok/s | LightHead tok/s | Gain | Stock repeat | LH E2E | Same-state | Fast coverage | Status | Run |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| Qwen3.5-9B INT4 | Dense | 1 | 1 | 82.89 | 95.55 | +15.27% | 100.00% | 100.00% | 100.00% PASS | 99.22% | MATCH_OBSERVED | rfc_qwen35_9b_tp1 |
| Qwen3.5-9B INT4 | Dense | 1 | 16 | 985.44 | 1148.19 | +16.51% | 100.00% | 100.00% | 100.00% PASS | 100.00% | MATCH_OBSERVED | rfc_qwen35_9b_tp1 |
| Qwen3.5-9B INT4 | Dense | 1 | 32 | 1609.27 | 1883.27 | +17.03% | 100.00% | 100.00% | 100.00% PASS | 99.90% | MATCH_OBSERVED | rfc_qwen35_9b_tp1 |
| Qwen3.5-9B INT4 | Dense | 1 | 64 | 2285.63 | 2747.12 | +20.19% | 100.00% | 100.00% | 100.00% PASS | 99.96% | MATCH_OBSERVED | rfc_qwen35_9b_tp1 |
| Qwen3.5-9B INT4 | Dense | 2 | 1 | 132.31 | 140.35 | +6.07% | 100.00% | 100.00% | 100.00% PASS | 99.22% | MATCH_OBSERVED | rfc_qwen35_9b_tp2 |
| Qwen3.5-9B INT4 | Dense | 2 | 16 | 1238.65 | 1384.84 | +11.80% | 100.00% | 100.00% | 100.00% PASS | 99.22% | MATCH_OBSERVED | rfc_qwen35_9b_tp2 |
| Qwen3.5-9B INT4 | Dense | 2 | 32 | 2022.38 | 2422.79 | +19.80% | 100.00% | 100.00% | 100.00% PASS | 99.22% | MATCH_OBSERVED | rfc_qwen35_9b_tp2 |
| Qwen3.5-9B INT4 | Dense | 2 | 64 | 2912.37 | 3811.53 | +30.87% | 100.00% | 100.00% | 100.00% PASS | 99.22% | MATCH_OBSERVED | rfc_qwen35_9b_tp2 |
| Qwen3.8-27B INT4 | Dense | 1 | 1 | 45.24 | 48.82 | +7.91% | 100.00% | 100.00% | 100.00% PASS | 98.44% | MATCH_OBSERVED | rfc_qwen38_tp1 |
| Qwen3.8-27B INT4 | Dense | 1 | 16 | 450.77 | 467.33 | +3.67% | 100.00% | 100.00% | 100.00% PASS | 97.95% | MATCH_OBSERVED | rfc_qwen38_tp1 |
| Qwen3.8-27B INT4 | Dense | 1 | 32 | 705.11 | 723.89 | +2.66% | 100.00% | 100.00% | 100.00% PASS | 97.95% | MATCH_OBSERVED | rfc_qwen38_tp1 |
| Qwen3.8-27B INT4 | Dense | 1 | 64 | 721.58 | 749.58 | +3.88% | 100.00% | 100.00% | 100.00% INCOMPLETE | 93.97% | INCOMPLETE | rfc_qwen38_tp1 |
| Qwen3.8-27B INT4 | Dense | 2 | 1 | 71.76 | 73.35 | +2.22% | 100.00% | 100.00% | 100.00% PASS | 99.22% | MATCH_OBSERVED | rfc_qwen38 |
| Qwen3.8-27B INT4 | Dense | 2 | 16 | 606.38 | 631.08 | +4.07% | 68.75% | 68.75% | 100.00% PASS | 99.22% | STOCK_NONDETERMINISTIC | rfc_qwen38 |
| Qwen3.8-27B INT4 | Dense | 2 | 32 | 975.06 | 1045.47 | +7.22% | 73.14% | 73.14% | 100.00% PASS | 99.22% | STOCK_NONDETERMINISTIC | rfc_qwen38 |
| Qwen3.8-27B INT4 | Dense | 2 | 64 | 973.08 | 928.60 | -4.57% | 76.78% | 76.78% | 100.00% INCOMPLETE | 0.00% | NO_ATTEMPTS | rfc_qwen38 |
| Gemma4 E4B INT4 | Dense | 1 | 1 | 123.32 | 137.87 | +11.80% | 100.00% | 100.00% | 100.00% PASS | 98.44% | MATCH_OBSERVED | rfc_gemma4_e4b_tp1 |
| Gemma4 E4B INT4 | Dense | 1 | 16 | 1378.37 | 1536.44 | +11.47% | 100.00% | 100.00% | 100.00% PASS | 98.68% | MATCH_OBSERVED | rfc_gemma4_e4b_tp1 |
| Gemma4 E4B INT4 | Dense | 1 | 32 | 2377.26 | 2726.28 | +14.68% | 100.00% | 100.00% | 100.00% PASS | 98.68% | MATCH_OBSERVED | rfc_gemma4_e4b_tp1 |
| Gemma4 E4B INT4 | Dense | 1 | 64 | 3679.69 | 4530.21 | +23.11% | 100.00% | 100.00% | 100.00% PASS | 98.45% | MATCH_OBSERVED | rfc_gemma4_e4b_tp1 |
| Gemma4 E4B INT4 | Dense | 2 | 1 | 149.57 | 149.78 | +0.14% | 100.00% | 100.00% | 100.00% PASS | 99.22% | MATCH_OBSERVED | rfc_gemma4_e4b_tp2 |
| Gemma4 E4B INT4 | Dense | 2 | 16 | 1349.42 | 1472.07 | +9.09% | 100.00% | 100.00% | 100.00% PASS | 99.22% | MATCH_OBSERVED | rfc_gemma4_e4b_tp2 |
| Gemma4 E4B INT4 | Dense | 2 | 32 | 2294.70 | 2777.92 | +21.06% | 100.00% | 100.00% | 100.00% PASS | 99.22% | MATCH_OBSERVED | rfc_gemma4_e4b_tp2 |
| Gemma4 E4B INT4 | Dense | 2 | 64 | 3494.04 | 4940.59 | +41.40% | 100.00% | 100.00% | 100.00% PASS | 99.22% | MATCH_OBSERVED | rfc_gemma4_e4b_tp2 |
| Qwen3.6-35B-A3B INT4 | MoE | 1 | 1 | 116.83 | 127.39 | +9.04% | 100.00% | 100.00% | 100.00% PASS | 100.00% | MATCH_OBSERVED | rfc_qwen36_tp1 |
| Qwen3.6-35B-A3B INT4 | MoE | 1 | 16 | 933.83 | 1018.88 | +9.11% | 87.65% | 82.74% | 100.00% PASS | 99.95% | STOCK_NONDETERMINISTIC | rfc_qwen36_tp1 |
| Qwen3.6-35B-A3B INT4 | MoE | 1 | 32 | 1406.52 | 1562.94 | +11.12% | 87.16% | 89.28% | 100.00% PASS | 99.99% | STOCK_NONDETERMINISTIC | rfc_qwen36_tp1 |
| Qwen3.6-35B-A3B INT4 | MoE | 1 | 64 | 1914.39 | 2192.66 | +14.54% | 83.62% | 82.56% | 100.00% PASS | 99.96% | STOCK_NONDETERMINISTIC | rfc_qwen36_tp1 |
| Qwen3.6-35B-A3B INT4 | MoE | 2 | 1 | 151.53 | 141.05 | -6.91% | 100.00% | 100.00% | 100.00% PASS | 99.22% | MATCH_OBSERVED | rfc_qwen36 |
| Qwen3.6-35B-A3B INT4 | MoE | 2 | 16 | 1253.90 | 1301.71 | +3.81% | 80.13% | 81.64% | 100.00% PASS | 99.22% | STOCK_NONDETERMINISTIC | rfc_qwen36 |
| Qwen3.6-35B-A3B INT4 | MoE | 2 | 32 | 1913.70 | 2146.22 | +12.15% | 86.89% | 86.63% | 100.00% PASS | 99.22% | STOCK_NONDETERMINISTIC | rfc_qwen36 |
| Qwen3.6-35B-A3B INT4 | MoE | 2 | 64 | 2687.26 | 3311.58 | +23.23% | 82.46% | 81.36% | 100.00% PASS | 99.22% | STOCK_NONDETERMINISTIC | rfc_qwen36 |
| Gemma4-26B-A4B FP8 | MoE | 2 | 1 | 146.81 | 146.25 | -0.38% | 100.00% | 100.00% | 100.00% PASS | 99.22% | MATCH_OBSERVED | rfc_gemma4 |
| Gemma4-26B-A4B FP8 | MoE | 2 | 16 | 914.13 | 964.77 | +5.54% | 100.00% | 100.00% | 100.00% PASS | 99.22% | MATCH_OBSERVED | rfc_gemma4 |
| Gemma4-26B-A4B FP8 | MoE | 2 | 32 | 1498.14 | 1672.09 | +11.61% | 100.00% | 100.00% | 100.00% PASS | 99.22% | MATCH_OBSERVED | rfc_gemma4 |
| Gemma4-26B-A4B FP8 | MoE | 2 | 64 | 2336.28 | 2868.88 | +22.80% | 100.00% | 100.00% | 100.00% PASS | 99.22% | MATCH_OBSERVED | rfc_gemma4 |

**Interpretation**

- Dense Qwen3.5-9B and Gemma4 E4B: stock and LightHead E2E token agreement 100% at every measured C and TP. Gemma4 E4B TP2 C64: +41.40%.
- Qwen3.6-35B-A3B MoE: stock itself diverges at C≥16 for TP1 and TP2, while same-state verification passes. This is not evidence that LightHead alone causes divergence.
- Dense Qwen3.8-27B: TP1 stock and LightHead agree; TP2 stock itself diverges at C≥16. C64 TP2 has zero fast attempts; C64 TP1 and TP2 diagnostic coverage is incomplete.
- Gemma4-26B-A4B FP8 MoE TP2 is fully reproducible in this experiment. Therefore MoE versus dense is an interesting explanatory factor, but neither architecture nor TP alone explains all observations. Compare model body backend/quantization, expert routing, batch shape and floating-point reductions before making causal claims.
- Same-state agreement is 100% among checked tokens in all rows; PASS only where the verification completed. INCOMPLETE is not a PASS. E2E agreement is measured against stock1 with seeded stochastic sampling; stock repeat compares stock2 with stock1.

## Reproduce measurements

Run from the repository root, in the same vLLM/LightHead container. Record exact versions and device topology before each platform's measurements. Avoid overwriting completed run directories: the benchmark rejects an existing `--out`.

```bash
git rev-parse HEAD
nvidia-smi
nvidia-smi topo -m
python - <<'PY'
import torch, vllm
print('torch', torch.__version__, 'CUDA', torch.version.cuda)
print('vLLM', vllm.__version__)
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_properties(i))
PY
```

General helper, parameterized by device list, TP, checkpoint, dtype, coarse bits, KV-cache budget per GPU (GiB), GPU memory utilization and run directory:

```bash
export VLLM_ENABLE_V1_MULTIPROCESSING=0

bench() {
  local devices=$1 tp=$2 model=$3 dtype=$4 bits=$5 kv=$6 util=$7 run=$8
  local -a tp_args=()
  if [ "$tp" = 2 ]; then
    tp_args=(--tp2-query-fallback --tp2-query-mode direct_fused_global)
  fi
  CUDA_VISIBLE_DEVICES="$devices" python scripts/benchmark_speed.py \
    --model "$model" --dtype "$dtype" --tp "$tp" \
    --linear-backend auto --lighthead-mode performance \
    --batch-sizes 1 16 32 64 --max-m 64 \
    --head-shapes $(seq 1 16) 32 64 \
    --progressive-base-bits "$bits" "${tp_args[@]}" \
    --gpu-memory-utilization "$util" \
    --kv-cache-memory-bytes $((kv * 1024**3)) \
    --input-len 1024 --output-len 128 --max-model-len 2048 --fixed-m \
    --temperature 0.6 --sample-k 20 --top-p 0.95 \
    --stock-repeats 2 --speed-repeats 2 --assume-rn --out "$run" && \
  CUDA_VISIBLE_DEVICES="$devices" python scripts/verify_same_state.py \
    --from-run "$run" --assume-rn --out "${run}_same_state"
}
```

These commands reconstruct the previously supplied commands and planned INT4 measurements; inspect each run's `c*/stock1/config.json` for authoritative settings. Snapshot IDs above permit matching checkpoint revisions; use a pinned local HF snapshot path when repeating after upstream changes.

### L40S TP1
```bash
bench 0 1 InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 half 5 8 0.9 runs/rfc_qwen35_9b_tp1
bench 0 1 RedHatAI/Qwen3.8-27B-INT4 bfloat16 7 12 0.9 runs/rfc_qwen38_tp1
bench 0 1 google/gemma-4-E4B-it-qat-w4a16-ct bfloat16 7 4 0.9 runs/rfc_gemma4_e4b_tp1
bench 0 1 QuantTrio/Qwen3.6-35B-A3B-AWQ half 5 8 0.9 runs/rfc_qwen36_tp1
bench 0 1 InfiniCloud/gemma-4-26B-A4B-it-GPTQ-INT4-G64 bfloat16 7 8 0.9 runs/rfc_gemma4_int4_tp1
```

### L40S TP2

Historical Qwen3.6/Qwen3.8/FP8 Gemma4 used the default 4 GiB per GPU and 0.6 utilization in the previously supplied commands. The Qwen3.5 and E4B TP2 commands used 0.9 utilization with explicit budgets. The planned Gemma4 26B INT4 TP2 command uses 8 GiB. If retesting Qwen3.8 C64 with increased KV budget, use a new run directory; do not replace the NO_ATTEMPTS historical result.

```bash
bench 0,1 2 InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 half 5 8 0.9 runs/rfc_qwen35_9b_tp2
bench 0,1 2 RedHatAI/Qwen3.8-27B-INT4 bfloat16 7 4 0.6 runs/rfc_qwen38
bench 0,1 2 google/gemma-4-E4B-it-qat-w4a16-ct bfloat16 7 4 0.9 runs/rfc_gemma4_e4b_tp2
bench 0,1 2 QuantTrio/Qwen3.6-35B-A3B-AWQ half 5 4 0.6 runs/rfc_qwen36
bench 0,1 2 InfiniCloud/gemma-4-26B-A4B-it-GPTQ-INT4-G64 bfloat16 7 8 0.9 runs/rfc_gemma4_int4_tp2
# Historical FP8 comparison only
bench 0,1 2 RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic bfloat16 7 4 0.6 runs/rfc_gemma4
# Optional C64 coverage rerun; larger KV budget is a hypothesis, not a confirmed fix
bench 0,1 2 RedHatAI/Qwen3.8-27B-INT4 bfloat16 7 12 0.9 runs/rfc_qwen38_tp2_kv12
```

### DGX Spark (planned)

Run on the GB10 host, TP1 only. Use separate `runs/spark` so L40S and Spark results never mix. Same checkpoint and sampling settings; check unified-memory availability and native quantization support; adjust KV budget only when required and document any changes. These commands are not yet executed on Spark.

```bash
bench 0 1 InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 half 5 8 0.9 runs/spark/rfc_qwen35_9b_tp1
bench 0 1 RedHatAI/Qwen3.8-27B-INT4 bfloat16 7 12 0.9 runs/spark/rfc_qwen38_tp1
bench 0 1 google/gemma-4-E4B-it-qat-w4a16-ct bfloat16 7 4 0.9 runs/spark/rfc_gemma4_e4b_tp1
bench 0 1 QuantTrio/Qwen3.6-35B-A3B-AWQ half 5 8 0.9 runs/spark/rfc_qwen36_tp1
bench 0 1 InfiniCloud/gemma-4-26B-A4B-it-GPTQ-INT4-G64 bfloat16 7 8 0.9 runs/spark/rfc_gemma4_int4_tp1
```

## Aggregate new results

Run the included `scripts/summarize_rfc_benchmarks.py`. It resolves Hugging Face cached `models--ORG--REPO/snapshots/HASH` paths back to checkpoint IDs, preserves the revision in CSV, and uses the saved `model_id`, `model_requested`, and pinned `model_revision` from new run manifests / worker configurations. Old standard Hugging Face snapshot paths are decoded without any hardcoded hashes. Unknown legacy paths are retained rather than guessed. The CSV keeps both full checkpoint identity and revision; presentation aliases are optional. Mean throughput, independent token agreement, same-state checked/expected and coverage are separate. New runs retain the exact input `--model` even for custom local checkpoints; the existing resolved `settings.model` remains unchanged for offline workers.

```bash
python scripts/summarize_rfc_benchmarks.py --runs runs
python scripts/summarize_rfc_benchmarks.py --runs runs/spark
```

Outputs: `runs/rfc_results.csv`, `runs/rfc_results.md`, plus the corresponding files under `runs/spark`.
