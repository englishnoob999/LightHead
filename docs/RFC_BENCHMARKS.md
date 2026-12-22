# LightHead RFC benchmark log (L40S / DGX Spark)

Snapshot: 2026-12-22 JST. Source: initial aggregate results (36 model/TP/concurrency combinations), plus 8 additional Gemma4-26B-A4B AWQ INT4 correctness results. This is a working record, not yet a publication claim.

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

| Model | Architecture | HF checkpoint |
|---|---|---|
| Gemma4 E4B INT4 | Dense | google/gemma-4-E4B-it-qat-w4a16-ct |
| Qwen3.5-9B INT4 | Dense | InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 |
| Qwen3.8-27B INT4 | Dense | RedHatAI/Qwen3.8-27B-INT4 |
| Gemma4-26B-A4B FP8 | MoE | RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic |
| Qwen3.6-35B-A3B INT4 | MoE | QuantTrio/Qwen3.6-35B-A3B-AWQ |
| Gemma4-26B-A4B GPTQ INT4 G64 | MoE | InfiniCloud/gemma-4-26B-A4B-it-GPTQ-INT4-G64 |
| Gemma4-26B-A4B AWQ INT4 G32 | MoE | axteam/gemma-4-26B-A4B-it-AWQ-4bit |

Gemma4 E4B is the official QAT W4A16 checkpoint. The 26B FP8, GPTQ INT4 G64, and AWQ INT4 G32 are different checkpoints.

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
| Gemma4-26B-A4B GPTQ INT4 G64 | MoE | 1 | N/A | N/A | N/A | N/A |
| Gemma4-26B-A4B GPTQ INT4 G64 | MoE | 2 | N/A | N/A | N/A | N/A |

\* Incomplete fast-path coverage. † No LightHead attempts; not an accelerated comparison. N/A = not measured.

## L40S token agreement

**E2E agreement:** ○ = exact token agreement; × = mismatch despite reproducible Stock; − = the unmodified Stock vLLM runs already disagree with each other. For −, both Stock runs had LightHead disabled and used the same workload and sampling seeds. Independent end-to-end agreement is therefore not a valid isolated test of LightHead correctness for that configuration. N/A = not measured.

| Model | Type | TP | C1 | C16 | C32 | C64 |
|---|---|---:|:---:|:---:|:---:|:---:|
| Qwen3.5-9B INT4 | Dense | 1 | ○ | ○ | ○ | ○ |
| Qwen3.5-9B INT4 | Dense | 2 | ○ | ○ | ○ | ○ |
| Qwen3.8-27B INT4 | Dense | 1 | ○ | ○ | ○ | ○ * |
| Qwen3.8-27B INT4 | Dense | 2 | ○ | − | − | − † |
| Gemma4 E4B INT4 | Dense | 1 | ○ | ○ | ○ | ○ |
| Gemma4 E4B INT4 | Dense | 2 | ○ | ○ | ○ | ○ |
| Qwen3.6-35B-A3B INT4 | MoE | 1 | ○ | − | − | − |
| Qwen3.6-35B-A3B INT4 | MoE | 2 | ○ | − | − | − |
| Gemma4-26B-A4B FP8 | MoE | 2 | ○ | ○ | ○ | ○ |
| Gemma4-26B-A4B GPTQ INT4 G64 | MoE | 1 | N/A | N/A | N/A | N/A |
| Gemma4-26B-A4B GPTQ INT4 G64 | MoE | 2 | N/A | N/A | N/A | N/A |

\* Incomplete acceleration / same-state verification coverage. † No LightHead acceleration was attempted.

**Initial same-state verification:** 34 of 36 configurations completed and passed; every checked token agreed with native vLLM. The two incomplete configurations (Qwen3.8-27B, C=64, TP=1 and TP=2) are not counted as passes. This check compares identical live hidden states and sampling inputs, independently of model-level non-determinism.

## L40S detailed throughput

<details>
<summary>Show absolute throughput, agreement and fast-path coverage (36 configurations)</summary>

Same-state symbols: ○ = completed verification with exact agreement; × = verification detected a mismatch; △ = incomplete verification (not a pass). E2E symbols have the meaning defined above.

| Model | TP | C | Stock tok/s | LightHead tok/s | Gain | E2E | Same-state | Fast coverage | Run |
|---|---:|---:|---:|---:|---:|:---:|:---:|---:|---|
| Qwen3.5-9B INT4 | 1 | 1 | 82.89 | 95.55 | +15.27% | ○ | ○ | 99.22% | rfc_qwen35_9b_tp1 |
| Qwen3.5-9B INT4 | 1 | 16 | 985.44 | 1148.19 | +16.51% | ○ | ○ | 100.00% | rfc_qwen35_9b_tp1 |
| Qwen3.5-9B INT4 | 1 | 32 | 1609.27 | 1883.27 | +17.03% | ○ | ○ | 99.90% | rfc_qwen35_9b_tp1 |
| Qwen3.5-9B INT4 | 1 | 64 | 2285.63 | 2747.12 | +20.19% | ○ | ○ | 99.96% | rfc_qwen35_9b_tp1 |
| Qwen3.5-9B INT4 | 2 | 1 | 132.31 | 140.35 | +6.07% | ○ | ○ | 99.22% | rfc_qwen35_9b_tp2 |
| Qwen3.5-9B INT4 | 2 | 16 | 1238.65 | 1384.84 | +11.80% | ○ | ○ | 99.22% | rfc_qwen35_9b_tp2 |
| Qwen3.5-9B INT4 | 2 | 32 | 2022.38 | 2422.79 | +19.80% | ○ | ○ | 99.22% | rfc_qwen35_9b_tp2 |
| Qwen3.5-9B INT4 | 2 | 64 | 2912.37 | 3811.53 | +30.87% | ○ | ○ | 99.22% | rfc_qwen35_9b_tp2 |
| Qwen3.8-27B INT4 | 1 | 1 | 45.24 | 48.82 | +7.91% | ○ | ○ | 98.44% | rfc_qwen38_tp1 |
| Qwen3.8-27B INT4 | 1 | 16 | 450.77 | 467.33 | +3.67% | ○ | ○ | 97.95% | rfc_qwen38_tp1 |
| Qwen3.8-27B INT4 | 1 | 32 | 705.11 | 723.89 | +2.66% | ○ | ○ | 97.95% | rfc_qwen38_tp1 |
| Qwen3.8-27B INT4 | 1 | 64 | 721.58 | 749.58 | +3.88% | ○ | △ | 93.97% | rfc_qwen38_tp1 |
| Qwen3.8-27B INT4 | 2 | 1 | 71.76 | 73.35 | +2.22% | ○ | ○ | 99.22% | rfc_qwen38 |
| Qwen3.8-27B INT4 | 2 | 16 | 606.38 | 631.08 | +4.07% | − | ○ | 99.22% | rfc_qwen38 |
| Qwen3.8-27B INT4 | 2 | 32 | 975.06 | 1045.47 | +7.22% | − | ○ | 99.22% | rfc_qwen38 |
| Qwen3.8-27B INT4 | 2 | 64 | 973.08 | 928.60 | -4.57% | − | △ | 0.00% | rfc_qwen38 |
| Gemma4 E4B INT4 | 1 | 1 | 123.32 | 137.87 | +11.80% | ○ | ○ | 98.44% | rfc_gemma4_e4b_tp1 |
| Gemma4 E4B INT4 | 1 | 16 | 1378.37 | 1536.44 | +11.47% | ○ | ○ | 98.68% | rfc_gemma4_e4b_tp1 |
| Gemma4 E4B INT4 | 1 | 32 | 2377.26 | 2726.28 | +14.68% | ○ | ○ | 98.68% | rfc_gemma4_e4b_tp1 |
| Gemma4 E4B INT4 | 1 | 64 | 3679.69 | 4530.21 | +23.11% | ○ | ○ | 98.45% | rfc_gemma4_e4b_tp1 |
| Gemma4 E4B INT4 | 2 | 1 | 149.57 | 149.78 | +0.14% | ○ | ○ | 99.22% | rfc_gemma4_e4b_tp2 |
| Gemma4 E4B INT4 | 2 | 16 | 1349.42 | 1472.07 | +9.09% | ○ | ○ | 99.22% | rfc_gemma4_e4b_tp2 |
| Gemma4 E4B INT4 | 2 | 32 | 2294.70 | 2777.92 | +21.06% | ○ | ○ | 99.22% | rfc_gemma4_e4b_tp2 |
| Gemma4 E4B INT4 | 2 | 64 | 3494.04 | 4940.59 | +41.40% | ○ | ○ | 99.22% | rfc_gemma4_e4b_tp2 |
| Qwen3.6-35B-A3B INT4 | 1 | 1 | 116.83 | 127.39 | +9.04% | ○ | ○ | 100.00% | rfc_qwen36_tp1 |
| Qwen3.6-35B-A3B INT4 | 1 | 16 | 933.83 | 1018.88 | +9.11% | − | ○ | 99.95% | rfc_qwen36_tp1 |
| Qwen3.6-35B-A3B INT4 | 1 | 32 | 1406.52 | 1562.94 | +11.12% | − | ○ | 99.99% | rfc_qwen36_tp1 |
| Qwen3.6-35B-A3B INT4 | 1 | 64 | 1914.39 | 2192.66 | +14.54% | − | ○ | 99.96% | rfc_qwen36_tp1 |
| Qwen3.6-35B-A3B INT4 | 2 | 1 | 151.53 | 141.05 | -6.91% | ○ | ○ | 99.22% | rfc_qwen36 |
| Qwen3.6-35B-A3B INT4 | 2 | 16 | 1253.90 | 1301.71 | +3.81% | − | ○ | 99.22% | rfc_qwen36 |
| Qwen3.6-35B-A3B INT4 | 2 | 32 | 1913.70 | 2146.22 | +12.15% | − | ○ | 99.22% | rfc_qwen36 |
| Qwen3.6-35B-A3B INT4 | 2 | 64 | 2687.26 | 3311.58 | +23.23% | − | ○ | 99.22% | rfc_qwen36 |
| Gemma4-26B-A4B FP8 | 2 | 1 | 146.81 | 146.25 | -0.38% | ○ | ○ | 99.22% | rfc_gemma4 |
| Gemma4-26B-A4B FP8 | 2 | 16 | 914.13 | 964.77 | +5.54% | ○ | ○ | 99.22% | rfc_gemma4 |
| Gemma4-26B-A4B FP8 | 2 | 32 | 1498.14 | 1672.09 | +11.61% | ○ | ○ | 99.22% | rfc_gemma4 |
| Gemma4-26B-A4B FP8 | 2 | 64 | 2336.28 | 2868.88 | +22.80% | ○ | ○ | 99.22% | rfc_gemma4 |

</details>

### Interpretation

- Qwen3.5-9B and Gemma4 E4B show complete E2E agreement at every measured concurrency and both TP sizes. Gemma4 E4B TP2 reaches +41.40% at C64.
- On Qwen3.6-35B-A3B at C≥16 for both TP sizes and Qwen3.8-27B at C≥16 for TP2, repeated **Stock vLLM without LightHead** already produced different output tokens. Same-state checks passed where coverage completed.
- Gemma4-26B-A4B FP8 shows exact E2E agreement at every measured C on TP2. Architecture and TP alone do not explain the observed baseline non-determinism.
- Qwen3.8-27B TP2 at C64 had zero fast-path attempts. Its measured time is not evidence of accelerated throughput.

## Additional Gemma4-26B-A4B AWQ INT4 G32 correctness results

Checkpoint: `axteam/gemma-4-26B-A4B-it-AWQ-4bit` (L40S, stochastic top-k/top-p, as above).

| TP | Check | C1 | C16 | C32 | C64 |
|---:|---|:---:|:---:|:---:|:---:|
| 1 | E2E | − | − | − | − |
| 1 | Same-state | ○ | ○ | ○ | ○ |
| 2 | E2E | − | − | − | − |
| 2 | Same-state | ○ | ○ | ○ | **×** |

○ = exact token agreement, × = same-state mismatch, − = repeated Stock vLLM runs already diverged with LightHead disabled. Stock repeats diverged at every tested concurrency on both TP sizes. The − does not remove or excuse any same-state mismatch.

- TP=1: 14,464/14,464 checked tokens agreed; all four configurations passed.
- TP=2: C1, C16 and C32 passed. At C64, **8,190/8,192 checked tokens agreed; two tokens mismatched** despite verified identical hidden states and sampling inputs. Both ranks agreed with each other, but not with the native reference for those two positions.

Gemma 4's logit softcap can produce rounded ties. Differences in floating-point accumulation order during FP16/BF16 logit computation can also change values near sampling boundaries. These are potential sources of token mismatches; the specific cause of the two observed mismatches has not yet been established.

A separate TP2 C64 query-shadow rerun checked 8,128 accelerated rows: all sampled tokens matched, with no audited top-k candidate omissions or threshold violations. However, 17 of 520,192 retained logit values differed from the native projection (maximum absolute error 0.0625). This supports investigating numerical differences in recomputation; it does not establish the cause of the original two mismatches or invalidate the earlier failure.

The AWQ correctness results are separate from the initial throughput table pending the complete aggregate throughput data for this checkpoint.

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

These commands reconstruct the previously supplied commands and planned INT4 measurements; inspect each run's `c*/stock1/config.json` for authoritative settings. Use a pinned local HF snapshot path when repeating after upstream changes.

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

### Additional L40S AWQ INT4 G32

```bash
bench 0 1 axteam/gemma-4-26B-A4B-it-AWQ-4bit bfloat16 7 8 0.9 runs/rfc_gemma4_awq_tp1
bench 0,1 2 axteam/gemma-4-26B-A4B-it-AWQ-4bit bfloat16 7 8 0.9 runs/rfc_gemma4_awq_tp2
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
