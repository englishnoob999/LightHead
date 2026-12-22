# LightHead benchmarks (L40S / DGX Spark)

Snapshot: 2026-12-23 JST. Source: 64 measured platform/model/TP/concurrency combinations (44 L40S, 20 DGX Spark). This is a working record, not yet a publication claim.

## Hardware and experiment settings

| Platform | Hardware | TP | Status |
|---|---|---|---|
| L40S server | NVIDIA L40S × 2, 48 GB VRAM per GPU | 1, 2 | Measured below |
| DGX Spark | NVIDIA GB10, single GPU, 128 GB unified memory | 1 | Measured below |

- Stock: vLLM without Qrita, same model and sampling settings as LightHead; stock and speed each run twice. Gains use mean throughput, or Stock run 1 where only that value is available.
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

## L40S throughput

Each cell: **Stock vLLM → LightHead throughput (tok/s), with relative gain in parentheses.**

| Model | Type | TP | C1 | C16 | C32 | C64 |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.5-9B INT4 | Dense | 1 | 82.89 → **95.55** (+15.27%) | 985.44 → **1148.19** (+16.51%) | 1609.27 → **1883.27** (+17.03%) | 2285.63 → **2747.12** (+20.19%) |
| Qwen3.5-9B INT4 | Dense | 2 | 132.31 → **140.35** (+6.07%) | 1238.65 → **1384.84** (+11.80%) | 2022.38 → **2422.79** (+19.80%) | 2912.37 → **3811.53** (+30.87%) |
| Qwen3.8-27B INT4 | Dense | 1 | 45.24 → **48.82** (+7.91%) | 450.77 → **467.33** (+3.67%) | 705.11 → **723.89** (+2.66%) | 721.58 → **749.58** (+3.88%) |
| Qwen3.8-27B INT4 | Dense | 2 | 71.76 → **73.35** (+2.22%) | 606.38 → **631.08** (+4.07%) | 975.06 → **1045.47** (+7.22%) | 973.82 → **1044.01** (+7.21%) |
| Gemma4 E4B INT4 | Dense | 1 | 123.32 → **137.87** (+11.80%) | 1378.37 → **1536.44** (+11.47%) | 2377.26 → **2726.28** (+14.68%) | 3679.69 → **4530.21** (+23.11%) |
| Gemma4 E4B INT4 | Dense | 2 | 149.57 → **149.78** (+0.14%) | 1349.42 → **1472.07** (+9.09%) | 2294.70 → **2777.92** (+21.06%) | 3494.04 → **4940.59** (+41.40%) |
| Qwen3.6-35B-A3B INT4 | MoE | 1 | 116.83 → **127.39** (+9.04%) | 933.83 → **1018.88** (+9.11%) | 1406.52 → **1562.94** (+11.12%) | 1914.39 → **2192.66** (+14.54%) |
| Qwen3.6-35B-A3B INT4 | MoE | 2 | 151.53 → **141.05** (-6.91%) | 1253.90 → **1301.71** (+3.81%) | 1913.70 → **2146.22** (+12.15%) | 2687.26 → **3311.58** (+23.23%) |
| Gemma4-26B-A4B FP8 | MoE | 2 | 146.81 → **146.25** (-0.38%) | 914.13 → **964.77** (+5.54%) | 1498.14 → **1672.09** (+11.61%) | 2336.28 → **2868.88** (+22.80%) |
| Gemma4-26B-A4B AWQ INT4 G32 | MoE | 1 | 124.11 → **142.00** (+14.41%) | 932.19 → **1016.13** (+9.00%) | 1503.21 → **1676.30** (+11.51%) | 2350.55 → **2739.75** (+16.56%) |
| Gemma4-26B-A4B AWQ INT4 G32 | MoE | 2 | 158.10 → **157.12** (-0.62%) | 1122.75 → **1197.13** (+6.62%) | 1820.31 → **2088.27** (+14.72%) | 2752.60 → **3532.16** (+28.32%) |

## L40S token agreement

Each cell: **E2E / same-state**.

- ○: exact token agreement.
- ×: mismatch.
- −: independent Stock vLLM runs already disagree, with LightHead disabled in both runs and identical workload and seeds. This makes E2E agreement unsuitable as an isolated test of LightHead correctness.

| Model | Type | TP | C1 | C16 | C32 | C64 |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.5-9B INT4 | Dense | 1 | ○ / ○ | ○ / ○ | ○ / ○ | ○ / ○ |
| Qwen3.5-9B INT4 | Dense | 2 | ○ / ○ | ○ / ○ | ○ / ○ | ○ / ○ |
| Qwen3.8-27B INT4 | Dense | 1 | ○ / ○ | ○ / ○ | ○ / ○ | ○ / ○ |
| Qwen3.8-27B INT4 | Dense | 2 | ○ / ○ | − / ○ | − / ○ | ○ / ○ |
| Gemma4 E4B INT4 | Dense | 1 | ○ / ○ | ○ / ○ | ○ / ○ | ○ / ○ |
| Gemma4 E4B INT4 | Dense | 2 | ○ / ○ | ○ / ○ | ○ / ○ | ○ / ○ |
| Qwen3.6-35B-A3B INT4 | MoE | 1 | ○ / ○ | − / ○ | − / ○ | − / ○ |
| Qwen3.6-35B-A3B INT4 | MoE | 2 | ○ / ○ | − / ○ | − / ○ | − / ○ |
| Gemma4-26B-A4B FP8 | MoE | 2 | ○ / ○ | ○ / ○ | ○ / ○ | ○ / ○ |
| Gemma4-26B-A4B AWQ INT4 G32 | MoE | 1 | − / ○ | − / ○ | − / ○ | − / ○ |
| Gemma4-26B-A4B AWQ INT4 G32 | MoE | 2 | − / ○ | − / ○ | − / ○ | − / **×**\* |

\* At high concurrency, differences in FP16/BF16 logit GEMM kernels and accumulation order, together with Gemma4's logit softcap, can change rounded logits and cutoff ties. These numerical effects make exact token agreement difficult.

- Qwen3.8 TP2/C64 retest: both LightHead runs matched Stock run 1 for all 64 sequences; same-state verification matched all 8,192 tokens, all on the fast path. Independent Stock repeatability was not reported for this retest; the earlier run was non-deterministic.
- Same-state verification: 43 of 44 configurations passed, and one failed. Gemma4-26B-A4B AWQ INT4 G32, TP2/C64: **8,190/8,192 tokens matched**, with two mismatches despite verified identical hidden states and sampling inputs.
- A separate TP2/C64 query-shadow rerun for that AWQ checkpoint matched all 8,128 checked accelerated rows and found no audited top-k candidate omissions or threshold violations. However, 17 of 520,192 retained logits differed from the native projection (maximum absolute error 0.0625). The original mismatch remains recorded above.

## DGX Spark throughput

Each cell: **Stock vLLM → LightHead throughput (tok/s), with relative gain in parentheses.**

| Model | Type | TP | C1 | C16 | C32 | C64 |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.5-9B INT4 | Dense | 1 | 22.06 → **27.06** (+22.67%) | 292.35 → **353.11** (+20.78%) | 464.88 → **571.63** (+22.96%) | 661.67 → **833.54** (+25.97%) |
| Qwen3.8-27B INT4 | Dense | 1 | 12.96 → **14.78** (+14.09%) | 135.49 → **142.39** (+5.10%) | 206.86 → **218.50** (+5.63%) | 214.07 → **227.99** (+6.50%) |
| Gemma4 E4B INT4 | Dense | 1 | 45.41 → **59.59** (+31.23%) | 536.61 → **681.94** (+27.08%) | 864.05 → **1185.31** (+37.18%) | 1265.37 → **1843.96** (+45.73%) |
| Qwen3.6-35B-A3B INT4 | MoE | 1 | 34.71 → **40.75** (+17.40%) | 282.40 → **324.34** (+14.85%) | 411.07 → **411.16** (+0.02%) | 557.96 → **559.52** (+0.28%) |
| Gemma4-26B-A4B GPTQ INT4 G64 | MoE | 1 | 48.88 → **67.61** (+38.31%) | 320.34 → **377.65** (+17.89%) | 506.04 → **611.07** (+20.75%) | 767.00 → **979.77** (+27.74%) |

## DGX Spark token agreement

Each cell: **E2E / same-state**. Symbols as above; △ means verification incomplete.

| Model | Type | TP | C1 | C16 | C32 | C64 |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.5-9B INT4 | Dense | 1 | ○ / ○ | ○ / ○ | ○ / ○ | ○ / ○ |
| Qwen3.8-27B INT4 | Dense | 1 | ○ / ○ | ○ / ○ | ○ / ○ | ○ / △ |
| Gemma4 E4B INT4 | Dense | 1 | ○ / ○ | ○ / ○ | ○ / ○ | ○ / ○ |
| Qwen3.6-35B-A3B INT4 | MoE | 1 | ○ / ○ | − / ○ | − / △ | − / △ |
| Gemma4-26B-A4B GPTQ INT4 G64 | MoE | 1 | − / ○ | − / ○ | − / ○ | − / ○ |

Same-state verification passed in 17 of 20 configurations. All checked tokens agreed in the remaining three; Qwen3.6 C32/C64 had no LightHead fast-path attempts, and Qwen3.8 C64 verification was incomplete.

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

General helper, parameterized by device list, TP, checkpoint, dtype, coarse bits, KV-cache budget per GPU (GiB), GPU memory utilization, run directory and optional single concurrency:

```bash
export VLLM_ENABLE_V1_MULTIPROCESSING=0

bench() {
  local devices=$1 tp=$2 model=$3 dtype=$4 bits=$5 kv=$6 util=$7 run=$8
  local -a tp_args=() cs=(1 16 32 64)
  if [ "$#" -ge 9 ]; then cs=("$9"); fi
  if [ "$tp" = 2 ]; then
    tp_args=(--tp2-query-fallback --tp2-query-mode direct_fused_global)
  fi
  CUDA_VISIBLE_DEVICES="$devices" python scripts/benchmark_speed.py \
    --model "$model" --dtype "$dtype" --tp "$tp" \
    --linear-backend auto --lighthead-mode performance \
    --batch-sizes "${cs[@]}" --max-m 64 \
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

These commands reconstruct the supplied benchmark commands; inspect each run's `c*/stock1/config.json` for authoritative settings. Use a pinned local HF snapshot path when repeating after upstream changes.

### L40S TP1
```bash
bench 0 1 InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 half 5 8 0.9 runs/rfc_qwen35_9b_tp1
bench 0 1 RedHatAI/Qwen3.8-27B-INT4 bfloat16 7 12 0.9 runs/rfc_qwen38_tp1
bench 0 1 google/gemma-4-E4B-it-qat-w4a16-ct bfloat16 7 4 0.9 runs/rfc_gemma4_e4b_tp1
bench 0 1 QuantTrio/Qwen3.6-35B-A3B-AWQ half 5 8 0.9 runs/rfc_qwen36_tp1
bench 0 1 InfiniCloud/gemma-4-26B-A4B-it-GPTQ-INT4-G64 bfloat16 7 8 0.9 runs/rfc_gemma4_int4_tp1
```

### L40S TP2

Historical Qwen3.6/Qwen3.8/FP8 Gemma4 used the default 4 GiB per GPU and 0.6 utilization in the previously supplied commands. The Qwen3.5 and E4B TP2 commands used 0.9 utilization with explicit budgets. The planned Gemma4 26B INT4 TP2 command uses 8 GiB. The Qwen3.8 TP2/C64 result above is the retest after mixed-prefill and M-padding support, with the same 4 GiB KV budget and 0.6 utilization.

```bash
bench 0,1 2 InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 half 5 8 0.9 runs/rfc_qwen35_9b_tp2
bench 0,1 2 RedHatAI/Qwen3.8-27B-INT4 bfloat16 7 4 0.6 runs/rfc_qwen38
bench 0,1 2 google/gemma-4-E4B-it-qat-w4a16-ct bfloat16 7 4 0.9 runs/rfc_gemma4_e4b_tp2
bench 0,1 2 QuantTrio/Qwen3.6-35B-A3B-AWQ half 5 4 0.6 runs/rfc_qwen36
bench 0,1 2 InfiniCloud/gemma-4-26B-A4B-it-GPTQ-INT4-G64 bfloat16 7 8 0.9 runs/rfc_gemma4_int4_tp2
# Historical FP8 comparison only
bench 0,1 2 RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic bfloat16 7 4 0.6 runs/rfc_gemma4
# C64-only retest after mixed-prefill and M-padding support:
# The final argument restricts the benchmark to C=64.
bench 0,1 2 RedHatAI/Qwen3.8-27B-INT4 bfloat16 7 4 0.6 runs/rfc_qwen38_tp2_mixed_c64 64
```

### Additional L40S AWQ INT4 G32

```bash
bench 0 1 axteam/gemma-4-26B-A4B-it-AWQ-4bit bfloat16 7 8 0.9 runs/rfc_gemma4_awq_tp1
bench 0,1 2 axteam/gemma-4-26B-A4B-it-AWQ-4bit bfloat16 7 8 0.9 runs/rfc_gemma4_awq_tp2
```

### DGX Spark

Run on the GB10 host, TP1 only. Use separate `runs/spark` so L40S and Spark results never mix. Same checkpoint and sampling settings; check unified-memory availability and native quantization support; adjust KV budget only when required and document any changes. Use GPU memory utilization 0.75 for unified memory; keep the explicit KV budget identical between Stock and LightHead.

```bash
bench 0 1 InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 half 5 8 0.75 runs/spark/rfc_qwen35_9b_tp1
bench 0 1 RedHatAI/Qwen3.8-27B-INT4 bfloat16 7 12 0.75 runs/spark/rfc_qwen38_tp1
bench 0 1 google/gemma-4-E4B-it-qat-w4a16-ct bfloat16 7 4 0.75 runs/spark/rfc_gemma4_e4b_tp1
bench 0 1 QuantTrio/Qwen3.6-35B-A3B-AWQ half 5 8 0.75 runs/spark/rfc_qwen36_tp1
bench 0 1 InfiniCloud/gemma-4-26B-A4B-it-GPTQ-INT4-G64 bfloat16 7 8 0.75 runs/spark/rfc_gemma4_int4_tp1
```

## Benchmark output files

Each run records throughput in `speed.csv` and `summary.csv`, independent sequence/token agreement in `accuracy.csv`, and same-state agreement in the corresponding diagnostic run's `accuracy.csv`. The manifest and worker configurations retain the original model identifier independently of the local checkpoint path.
