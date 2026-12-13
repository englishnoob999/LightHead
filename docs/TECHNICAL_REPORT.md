# LightHead: Certified Progressive Residual Refinement for LLM Output Projection

**Technical report — December 2026**  
Target environment: vLLM 0.34.0.

## Abstract

LightHead accelerates the language model output projection using a full-vocabulary INT5 projection followed by three selective one-bit residual refinements. Conservative error bounds identify candidates that can be safely excluded from finite top-$k$ sampling. The remaining candidates are recomputed using the original 16-bit weights, with a reference-compatible fallback when a certificate is inconclusive. No training, calibration data or checkpoint modification is required. On Qwen3-8B-GPTQ-Int4 with one NVIDIA L40S, LightHead improves end-to-end throughput by 12.46–13.86% over vLLM with Qrita and 14.20–17.39% over vLLM without Qrita. All 110,592 compared output tokens and 372 sequences match the Qrita-disabled reference. Candidate containment is mathematically established under explicit arithmetic assumptions; native-logit bit equality is empirically qualified.

## 1. Method

The output projection computes $z_i=h^\top w_i$ for each of $V$ vocabulary rows. For Qwen3-8B, $V=151{,}936$ and the hidden dimension is 4096. Its FP16 output projection contains approximately 1.16 GiB of weight data. Reading this entire matrix at every decoding step is expensive, particularly when the transformer already uses quantized weights.

LightHead separates candidate search from sampling. It first computes an INT5 approximation over the entire vocabulary. A small set of seed logits is recomputed from the original weights to establish a safe screening threshold. Three successive one-bit residual corrections tighten the error intervals only for surviving candidates. The remaining candidates are then recomputed with the original weights and passed to a compact sampler.

### 1.1 INT5 representation and three one-bit residuals

Let $w_i$ denote an original weight row and $q_i$ its INT5 approximation with group-wise scales. LightHead represents the residual progressively:

$$w_i=q_i+r_i^{(1)}+r_i^{(2)}+r_i^{(3)}+\varepsilon_i.$$

Each residual plane consists of one-bit signs and group-wise scales:

$$r^{(\ell)}_{it}=a^{(\ell)}_{i,g(t)}b^{(\ell)}_{it},\qquad b^{(\ell)}_{it}\in\{-1,+1\},\quad \ell=1,2,3.$$

Each plane is fitted to the residual left by the preceding representation. After $j$ refinements, the approximation is

$$q_i^{(j)}=q_i+\sum_{\ell=1}^{j}r_i^{(\ell)}.$$

Unlike a uniform eight-bit projection, only the five-bit base is evaluated across the full vocabulary. Each subsequent plane is evaluated on the remaining non-seed candidates. The three refinements progressively narrow conservative intervals for the native logits, allowing candidates to be discarded without reading their remaining planes.

The auxiliary representation requires five base bits and three residual bits per weight, excluding scales and error-bound metadata. It is stored alongside the original head, which remains available for recomputation and fallback. The quantization and residual scales are derived from weights alone; the certificate uses error metadata computed from the actual stored representation, not an assumption about quantization quality.

## 2. Conditional candidate-containment certificate

The following derivation describes the primary FP16 path. It summarizes the numerical contracts in [the directed-bound proof](bounds_directed_proof.md) and [the metadata proof](core_metadata_proof.md), with the current weighted grouping and partial-GEMM seed construction.

### 2.1 Arithmetic model

Let $h$ be a finite FP16 hidden state, $w_i$ the original FP16 vocabulary row, and $z_i$ the finite FP16 logit produced by the full native projection. The proof assumes normal FP32 round-to-nearest arithmetic (or corresponding FP32 FMA), with at most $2D+2$ roundings along any product-to-output path, followed by FP16 round-to-nearest-even. It excludes additional lower-precision reductions, operand flushing or undocumented arithmetic that violates this model, and overflow. The Humming coarse projection has a separate contract covering its decoded operands and accumulation.

Set $u=2^{-24}$, $n=2D+2$ and

$$\gamma_n=\frac{nu}{1-nu}.$$

Under the stated model, the native pre-rounding error is bounded by

$$E_i=\gamma_n\lVert h\rVert_2\lVert w_i\rVert_2.$$

The same form applies to the approximate dot product using the norm of its permitted decoded operands. These are conservative analytical bounds, not tolerances fitted to benchmark outcomes.

### 2.2 Initial interval

For a finite FP16 coarse logit $c_i$, a conservative bound on its inverse rounding cell is

$$\rho(c_i)=|c_i|2^{-10}+2^{-25}.$$

Let $Q_i$ bound the norm of the elementwise maximum magnitude of the two permitted base representations. Define

$$B_i=\gamma_n\lVert h\rVert_2 Q_i+\rho(c_i).$$

Then an enclosure for the unrounded approximate dot product is

$$[A_{i,0}^-,A_{i,0}^+]=[\operatorname{RD}(c_i-B_i),\operatorname{RU}(c_i+B_i)],$$

where RD and RU denote downward and upward rounding. Nonnegative radii and norms are evaluated with outward rounding.

### 2.3 Residual correction and weighted error bounds

The runtime evaluates each accessed residual plane with directed products and reductions and adds the resulting interval to the preceding dot-product interval. The resulting $[A_{i,j}^-,A_{i,j}^+]$ encloses the dot product of $h$ with the actual decoded base plus the first $j$ residuals.

Let $d_t$ be the positive, bounded power-of-two diagonal associated with channel $t$. For each disjoint certificate group $G$, define upward bounds

$$H_G\ge\lVert(h_t/d_t)_{t\in G}\rVert_2,\qquad R_{i,j,G}\ge\lVert(d_t e_{i,j,t})_{t\in G}\rVert_2.$$

Group-wise Cauchy–Schwarz gives

$$\left|h^\top(w_i-q_i^{(j)})\right|\le\sum_G H_G R_{i,j,G}=R_{i,j}.$$

Here $q_i^{(j)}$ refers to the actual permitted decoded base plus its residuals. Including $E_i$, an interval for the native FP16 output is

$$[L_{i,j},U_{i,j}]=\left[\operatorname{RN}_{16}(\operatorname{RD}(A_{i,j}^--(R_{i,j}+E_i))),\ \operatorname{RN}_{16}(\operatorname{RU}(A_{i,j}^++(R_{i,j}+E_i)))\right].$$

The implementation rounds the radius sum upward and intersects each newly constructed interval with previous valid intervals. Intersection preserves containment and ensures that refinement cannot widen the surviving interval. The arithmetic used to evaluate the bounds is outward-rounded.

### 2.4 Safe threshold and theorem

Let $S$ be a set of at least $k$ distinct seeds. In the FP16 implementation, each seed's partial-GEMM result $s_i$ supplies a conservative interval for the native logit using radius $2E_i+\rho(s_i)$. The two accumulation-error terms account for both the partial and full GEMM. Thus the threshold construction does not require an assumption that the seed output already equals the full output bit for bit; it requires the stated arithmetic model for both operations.

Let $T$ be the $k$-th largest seed lower endpoint and let $\tau$ be the $k$-th largest native logit over the entire vocabulary. Then

$$T\le\operatorname{kth}_{i\in S}z_i\le\tau.$$

For any token with $U_i<T$, containment implies

$$z_i\le U_i<T\le\tau.$$

Consequently, it cannot belong to the native top-$k$ support. Retaining all IDs with $U_i\ge T$, together with the seeds, preserves every native top-$k$ candidate, including all boundary ties. Invalid intervals, invalid candidate lists and nonfinite values cause fallback rather than unsafe pruning.

If fewer than $k$ seeds are available, a safe cutoff can instead be obtained from the $k$-th largest lower endpoint over the full initial interval set.

The result is a **conditional candidate-containment theorem**. It does not by itself prove that the retained logits computed by an opaque GPU GEMM are bit-identical to the full reference.

## 3. Sampling and fallback

The surviving candidates are recomputed from the original 16-bit weights. Partial and full GEMMs are mathematically equivalent for each retained row, but their floating-point implementations need not be bit-identical. LightHead qualifies the native-precision recomputation against the original vLLM head before enabling an accelerated shape. This qualification is empirical rather than a proof for all possible inputs.

The compact sampler applies finite top-$k$ and top-$p$ filtering to the recomputed logits, using the original token IDs, request seeds, token positions and native vLLM random-number helper. Candidate containment alone is not sufficient to prove a top-$p$ decision: the compact filtering certificate also checks that numerical uncertainty does not change the remove/keep boundary. The sampling reference is vLLM without Qrita (PyTorch top-k/top-p), not Qrita's implementation-specific filtering behavior.

**Fallback is part of the correctness design.** If screening is invalid, the candidate set exceeds a qualified capacity, or a sampling decision cannot be certified, LightHead takes a reference-compatible fallback rather than truncating the candidate set or accepting an uncertified result. Depending on the path, this can use dense filtering of retained candidates or require full original-precision recomputation and reference sampling. Unsupported requests bypass acceleration. In particular, stochastic top-p-only sampling without finite top-$k$ is not accelerated; greedy decoding uses the effective top-1 contract.

The plugin does not globally disable Qrita during ordinary serving. Eligible batches use LightHead's sampler; bypassed batches keep the original vLLM path. The reported sampling equivalence refers to the Qrita-disabled reference.

## 4. Evaluation

### 4.1 Candidate reduction across residual stages

The following measurements come from an earlier standalone LightHead prototype (`int5_sign111:fused:norm3:signed`), using the Qwen3-8B-GPTQ-Int4 head on NVIDIA L40S. The experiment used 384 captured hidden states, $M=1$, 32 seed candidates, temperature 0.6, top-$k=20$ and top-$p=0.95$. This is evidence for the progressive three-plane method, not a new candidate-count measurement of the current `progressive_int5` variant.

| Stage | Mean remaining non-seed candidates per hidden state |
|---|---:|
| Full vocabulary (before screening) | 151,936 total IDs |
| INT5 + initial screening | 1,767.42 |
| First 1-bit residual | 132.86 |
| Second 1-bit residual | 20.11 |
| Third 1-bit residual | 4.41 |

The three refinements reduce the mean non-seed candidate count by **99.75%** relative to the initial INT5 screening. Including the 32 already recomputed seeds, the mean final candidate set contains **36.41 distinct vocabulary IDs** (range 32–182), just 0.024% of the vocabulary. This is a logical candidate count, not the physical GEMM capacity or a measured memory-traffic reduction. No candidate-containment or head-bit errors were recorded in this experiment.

Source: archived per-step experiment records, using the `graph_stage0_count_sum` through `graph_stage3_count_sum` and `union_rows` fields. See the [extracted per-state counts](evidence/candidate_counts_m1.csv) and [experiment summary](evidence/candidate_counts_m1_summary.json).

### 4.2 End-to-end benchmark

Qwen3-8B-GPTQ-Int4; NVIDIA L40S (one GPU); vLLM 0.34.0; FP16 head; Marlin; TP1; input/output lengths up to 128/512 tokens; four waves with staggered generation lengths; temperature 0.6, top-k 20, top-p 0.95; explicit request seeds. Three timed repeats per configuration. Multiprocessing, Batch Invariance, async scheduling, prefix caching, batch-sharded sampling and FlashInfer sampling are disabled; KV cache is fixed at 4 GiB. All configurations use the same controlled settings. Qrita is the standard Qrita sampler baseline, not a claim of unrestricted default-server settings.

| C | vLLM w/o Qrita (tok/s) | vLLM w/ Qrita (tok/s) | LightHead (tok/s) | Gain vs. w/ Qrita | Gain vs. w/o Qrita | E2E token agreement¹ |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 123.69 | 124.31 | 141.25 | +13.62% | +14.20% | 6,144 / 6,144 |
| 2 | 181.41 | 184.86 | 210.49 | +13.86% | +16.03% | 9,216 / 9,216 |
| 4 | 296.27 | 304.48 | 345.83 | +13.58% | +16.73% | 15,360 / 15,360 |
| 8 | 518.93 | 539.09 | 609.10 | +12.99% | +17.37% | 27,648 / 27,648 |
| 16 | 932.07 | 972.93 | 1094.17 | +12.46% | +17.39% | 52,224 / 52,224 |

¹ Token agreement is evaluated against vLLM w/o Qrita; throughput and gains use the arithmetic mean of the three timed repeats. Each output comparison uses the first Qrita-disabled reference run for that concurrency.

LightHead improves throughput at every evaluated concurrency. All 15 LightHead repeat comparisons match all token positions (110,592/110,592) and complete token sequences and decoded texts (372/372). The two additional Qrita-disabled reference repeats at each concurrency also match the first reference (73,728/73,728 token positions; 248/248 sequences). Counts include repeated workloads, rather than unique prompts or independent statistical trials.

### 4.3 Same-state verification

In an earlier TP1 reference-profile experiment, the full original vLLM head and LightHead were evaluated using identical hidden states and sampling inputs. All 36,864 sampled tokens matched, with zero observed detailed head audit errors and 99.00% fast-path coverage (36,497/36,864). The audit includes candidate containment, retained native-logit bit equality and filtered-logit equality. It does not compare irrelevant logits that are intentionally not recomputed. This experiment is separate from the timed E2E benchmark.

## 5. Conclusion

LightHead uses low-bit arithmetic to search, not to approximate the final sampling logits. The INT5 projection and three one-bit residual refinements progressively eliminate irrelevant candidates, while original-precision recomputation and fallback preserve reference-compatible sampling under the stated numerical conditions. The reported E2E results show a 12.46–13.86% improvement over vLLM with Qrita and full observed token agreement against vLLM without Qrita. The analytical guarantee concerns candidate containment; bitwise GEMM equivalence and E2E reproducibility remain empirically evaluated properties.

For the full numerical contracts, see [Directed error-bound proof](bounds_directed_proof.md) and [Residual metadata and threshold proof](core_metadata_proof.md). Reproduction commands and implementation details are available in the [README](../README.md), [plugin guide](PLUGIN.md) and [development notes](DEVELOPMENT.md).
