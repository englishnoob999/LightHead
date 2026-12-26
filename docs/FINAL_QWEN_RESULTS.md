# Five-model Qwen serving results (NVIDIA L40S)

Reported on 2026-12-26 from `runs/qwen_final/matrix_summary.md`, using
the final matrix preset introduced in commit `c50de65`.
The user reported the matrix's gpu-04 vLLM build as
`0.1.dev26393+gf247de72b`. Per-case Git revisions, exact checkpoint
metadata and environment are recorded in the run manifests; they were
not supplied with this summary.

- 74/80 measured cells improved; geometric mean throughput ratio: 1.0512.
- Plain: 39/40 improved; geometric mean throughput ratio: 1.0703.
- Speculative: 35/40 improved; geometric mean throughput ratio: 1.0325.
- Comparing all eight configurations (TP1/2, Plain/Spec, Stock/LightHead)
  at each model and concurrency, LightHead wins 19/20 cells.
- Each measurement is one repeat; uncertainty and statistical
  significance are not established. Qwen4 TP2 MTP C1/C8 regressed.

## Full throughput matrix

Output tokens/s, Stock → LightHead (relative gain). All Stock rows
reported native Triton top-k/top-p dispatch.

| Model | TP | Decoding | Status | Stock sampler | C1 | C8 | C16 | C32 |
|---|---:|---|---|---|---:|---:|---:|---:|
| lazybrick/Qwen3.5-4B-Kiln-GPTQ-W4A16-g128 | 1 | Plain | qualified | native_triton_top_k_top_p | 183.57 → **220.49** (+20.11%) | 1060.67 → **1193.67** (+12.54%) | 1619.68 → **1766.42** (+9.06%) | 2213.36 → **2392.73** (+8.10%) |
| lazybrick/Qwen3.5-4B-Kiln-GPTQ-W4A16-g128 | 1 | EAGLE3 (3 tokens) | target_replay_only | native_triton_top_k_top_p | 250.17 → **260.49** (+4.13%)† | 1424.84 → **1500.51** (+5.31%)† | 1929.94 → **1954.47** (+1.27%)† | 1955.14 → **2023.12** (+3.48%)† |
| lazybrick/Qwen3.5-4B-Kiln-GPTQ-W4A16-g128 | 2 | Plain | qualified | native_triton_top_k_top_p | 248.45 → **278.87** (+12.24%) | 1342.66 → **1465.44** (+9.14%) | 1928.46 → **2124.59** (+10.17%) | 2610.26 → **2868.05** (+9.88%) |
| lazybrick/Qwen3.5-4B-Kiln-GPTQ-W4A16-g128 | 2 | EAGLE3 (3 tokens) | target_and_draft_replay | native_triton_top_k_top_p | 233.04 → **245.82** (+5.48%) | 1355.26 → **1415.80** (+4.47%) | 2173.58 → **2267.78** (+4.33%) | 2536.90 → **2837.13** (+11.83%) |
| InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 | 1 | Plain | qualified | native_triton_top_k_top_p | 89.98 → **104.33** (+15.95%) | 583.40 → **656.15** (+12.47%) | 978.63 → **1068.04** (+9.14%) | 1463.66 → **1563.68** (+6.83%) |
| InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 | 1 | EAGLE3 (3 tokens) | target_and_draft_replay | native_triton_top_k_top_p | 155.99 → **178.82** (+14.64%) | 902.22 → **978.29** (+8.43%) | 1335.43 → **1383.19** (+3.58%) | 1656.09 → **1647.12** (-0.54%) |
| InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 | 2 | Plain | qualified | native_triton_top_k_top_p | 152.94 → **172.35** (+12.69%) | 918.43 → **1009.73** (+9.94%) | 1417.25 → **1541.26** (+8.75%) | 1995.82 → **2121.41** (+6.29%) |
| InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128 | 2 | EAGLE3 (3 tokens) | target_and_draft_replay | native_triton_top_k_top_p | 223.65 → **236.40** (+5.70%) | 1240.71 → **1343.47** (+8.28%) | 1731.27 → **1909.92** (+10.32%) | 2088.67 → **2310.93** (+10.64%) |
| QuantTrio/Qwen3.6-35B-A3B-AWQ | 1 | Plain | qualified | native_triton_top_k_top_p | 132.85 → **146.81** (+10.51%) | 568.52 → **600.84** (+5.68%) | 795.59 → **827.24** (+3.98%) | 1098.69 → **1147.07** (+4.40%) |
| QuantTrio/Qwen3.6-35B-A3B-AWQ | 1 | EAGLE3 (3 tokens) | target_and_draft_replay | native_triton_top_k_top_p | 228.17 → **247.22** (+8.35%) | 844.57 → **856.17** (+1.37%) | 1174.29 → **1209.37** (+2.99%) | 1465.88 → **1486.64** (+1.42%) |
| QuantTrio/Qwen3.6-35B-A3B-AWQ | 2 | Plain | qualified | native_triton_top_k_top_p | 183.58 → **195.68** (+6.59%) | 813.61 → **848.20** (+4.25%) | 1114.99 → **1164.38** (+4.43%) | 1534.62 → **1574.83** (+2.62%) |
| QuantTrio/Qwen3.6-35B-A3B-AWQ | 2 | EAGLE3 (3 tokens) | target_and_draft_replay | native_triton_top_k_top_p | 220.28 → **223.22** (+1.33%) | 1148.12 → **1187.40** (+3.42%) | 1624.03 → **1675.39** (+3.16%) | 1957.37 → **2088.61** (+6.70%) |
| RedHatAI/Qwen3.8-27B-INT4 | 1 | Plain | qualified | native_triton_top_k_top_p | 47.71 → **52.55** (+10.14%) | 289.89 → **311.91** (+7.60%) | 452.24 → **476.03** (+5.26%) | 612.53 → **638.21** (+4.19%) |
| RedHatAI/Qwen3.8-27B-INT4 | 1 | MTP (2 tokens, Native draft) | target_replay_only (audit skipped; throughput only) | native_triton_top_k_top_p | 75.35 → **79.69** (+5.76%) | 414.47 → **427.59** (+3.17%) | 585.30 → **596.24** (+1.87%) | 581.22 → **596.83** (+2.69%) |
| RedHatAI/Qwen3.8-27B-INT4 | 2 | Plain | qualified | native_triton_top_k_top_p | 79.99 → **86.38** (+7.99%) | 437.20 → **459.12** (+5.01%) | 670.74 → **701.92** (+4.65%) | 904.32 → **938.95** (+3.83%) |
| RedHatAI/Qwen3.8-27B-INT4 | 2 | MTP (2 tokens, Native draft) | target_replay_only (audit skipped; throughput only) | native_triton_top_k_top_p | 117.97 → **118.59** (+0.53%) | 593.03 → **611.34** (+3.09%) | 818.92 → **833.63** (+1.80%) | 816.44 → **843.08** (+3.26%) |
| Brian6145/Qwen4-35B-A3B-AWQ-INT4 | 1 | Plain | qualified | native_triton_top_k_top_p | 116.04 → **124.22** (+7.05%) | 491.51 → **506.36** (+3.02%) | 697.27 → **703.19** (+0.85%) | 929.99 → **925.04** (-0.53%) |
| Brian6145/Qwen4-35B-A3B-AWQ-INT4 | 1 | MTP (2 tokens, Native draft) | target_replay_only (audit skipped; throughput only) | native_triton_top_k_top_p | 164.91 → **170.57** (+3.43%) | 701.08 → **709.76** (+1.24%) | 866.58 → **853.30** (-1.53%) | 869.43 → **860.48** (-1.03%) |
| Brian6145/Qwen4-35B-A3B-AWQ-INT4 | 2 | Plain | qualified | native_triton_top_k_top_p | 147.27 → **151.48** (+2.86%) | 637.75 → **651.18** (+2.11%) | 885.58 → **921.67** (+4.08%) | 1148.50 → **1155.99** (+0.65%) |
| Brian6145/Qwen4-35B-A3B-AWQ-INT4 | 2 | MTP (2 tokens, Native draft) | target_replay_only (audit skipped; throughput only) | native_triton_top_k_top_p | 158.77 → **146.70** (-7.60%) | 874.54 → **748.39** (-14.42%) | 1276.93 → **1295.32** (+1.44%) | 1467.58 → **1479.76** (+0.83%) |

† Qwen3.5-4B TP1 EAGLE3 has target replay only; expected accelerated draft
replay was not established. TP2 EAGLE3 reports target and draft replay
when observed. MTP separate same-state audits were skipped (throughput
only), and startup qualification/replay does not prove exact agreement.
Earlier same-state results are separately documented in [SERVING_RESULTS.md](SERVING_RESULTS.md).

### Resumable five-model Qwen serving matrix (L40S)

Run the final preset from the installed checkout:

```bash
python scripts/benchmark_matrix.py --final-qwen --skip-mtp-shadow --repeats 1 --out runs/qwen_final
```

This schedules 20 Stock/LightHead pairs (40 timed arms): Qwen3.5-4B GPTQ,
Qwen3.5-9B GPTQ, Qwen3.6-35B-A3B AWQ, Qwen3.8-27B INT4 and Qwen4-35B-A3B
AWQ, each TP1/TP2 and Plain/Spec; concurrency 1/8/16/32, 128 prompts,
256 output tokens, temperature 0.6, top-k 20, top-p 0.95.
EAGLE3 uses three draft tokens for 4B/9B/35B-A3B; native MTP uses two
for Qwen3.8 and Qwen4. The 35B EAGLE3 checkpoint is the previously converted
`drafts/qwen36_eagle3_vllm` (override via `--qwen36-draft`).
The 4B EAGLE3 checkpoint is `yuyijiong/Qwen3.5-4B-Eagle3`;
its TP1 run showed target-only replay and its TP2 run showed target and draft
replay. Override with `--qwen35-4b-draft` in a fresh matrix if needed.

The preset keeps INT5/FP16 for the Qwen3.x models, INT7/BF16 for Qwen4,
ordinary FP16 TP1 radix cutoff, ordinary TP2 exact Triton dense Top-k
and device-only replay, and Qwen4 TP2 Stock BF16 reduction permission
plus explicit Lt for ordinary fallback. Spec uses the established device-only
TP2 route and Native compact EAGLE3 draft; experimental speculative Top-k,
tile-max, and fused restore remain off. The reported numbers measure the combined preset, not individual ablations.

Re-run exactly the same command (and output directory) after an interruption
or code fix. Completed Stock arms and complete qualified pairs are reused;
failed pairs receive new numbered attempts, and remaining cases continue.
The manifest pins workload and preset flags, not the Git revision:
`matrix_summary.csv` records each completed comparison's revision.
Stock compatibility is checked again before reuse. A changed workload,
checkpoint or preset requires a fresh output directory so unlike measurements
are not mixed. Failed and interrupted attempts retain logs.
Use `--dry-run` to see commands without loading models.
The Markdown and CSV summaries are refreshed after each case.
The command above intentionally skips the separate MTP same-state audit;
these are throughput results, not new correctness proofs. A missing
qualification or target replay is not accepted as a successful pair.
