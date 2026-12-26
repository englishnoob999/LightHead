# LightHead: Certified Progressive Residual Refinement for LLM Output Projection

**Technical report — December 2026**  
Target environment: vLLM Model Runner V2; see the benchmark page for the measured build.

## Abstract

LightHead accelerates the language model output projection using a full-vocabulary INT5 projection followed by three selective one-bit residual refinements. Conservative error bounds identify candidates that can be safely excluded from finite top-$k$ sampling. The remaining candidates are recomputed using the original 16-bit weights, with a reference-compatible fallback when a certificate is inconclusive. The base scales are fitted by a data-free, final-normalization-scale-aware weighted L3 objective. No training, calibration data or checkpoint modification is required. In a five-model Qwen HTTP serving matrix on NVIDIA L40S, LightHead improves 76 of 80 measured configurations (geometric mean +5.65%, peak +20.11%) against Stock vLLM with native Triton top-k/top-p. On DGX Spark (GB10), the two smaller Qwen models improve all 16 reported configurations, with a peak of +47.3%. Earlier Qwen3.5-9B same-state audits observed zero mismatches across 124,743 target rows/tokens and 63,256 draft rows. Candidate containment is mathematically established under explicit arithmetic assumptions; native-logit bit equality is empirically qualified.

## 1. Method

The output projection computes $z_i=h^\top w_i$ for each of $V$ vocabulary rows. For Qwen3-8B, $V=151{,}936$ and the hidden dimension is 4096. Its FP16 output projection contains approximately 1.16 GiB of weight data. Reading this entire matrix at every decoding step is expensive, particularly when the transformer already uses quantized weights.

LightHead separates candidate search from sampling. It first computes an INT5 approximation over the entire vocabulary. A small set of seed logits is recomputed from the original weights to establish a safe screening threshold. Three successive one-bit residual corrections tighten the error intervals only for surviving candidates. The remaining candidates are then recomputed with the original weights and passed to a compact sampler.

### 1.1 INT5 representation and three one-bit residuals

Let $w_i$ denote an original weight row and $q_i$ its INT5 approximation with group-wise scales. LightHead represents the residual progressively:

$$
w_i=q_i+r_i^{(1)}+r_i^{(2)}+r_i^{(3)}+\varepsilon_i.
$$

Each residual plane consists of one-bit signs and group-wise scales:

$$
r^{(\ell)}_{it}=a^{(\ell)}_{i,g(t)}b^{(\ell)}_{it},\qquad b^{(\ell)}_{it}\in\{-1,+1\},\quad \ell=1,2,3.
$$

Each plane is fitted to the residual left by the preceding representation. After $j$ refinements, the approximation is

$$
q_i^{(j)}=q_i+\sum_{\ell=1}^{j}r_i^{(\ell)}.
$$

Unlike a uniform eight-bit projection, only the five-bit base is evaluated across the full vocabulary. Each subsequent plane is evaluated on the remaining non-seed candidates. The three refinements progressively narrow conservative intervals for the native logits, allowing candidates to be discarded without reading their remaining planes.

The auxiliary representation requires five base bits and three residual bits per weight, excluding scales and error-bound metadata. It is stored alongside the original head, which remains available for recomputation and fallback. The quantization and residual scales are derived from the model's parameters alone; the certificate uses error metadata computed from the actual stored representation, not an assumption about quantization quality.

### 1.2 Norm-scale-aware weighted $L_p$ quantization

LightHead uses the learned scale of the final normalization layer as a data-free proxy for the relative importance of hidden channels. Write the post-normalization hidden state as

$$
h_t=\gamma_t \widehat h_t,
$$

where $\gamma_t$ is the effective learned scale and $\widehat h_t$ is the normalized activation before the scale is applied. The magnitude $|\gamma_t|$ provides a heuristic for channel importance without collecting calibration activations. It is not an upper bound on the activation. For zero-centered RMSNorm, the effective scale is $1+\gamma_t^{\mathrm{stored}}$. If the model has no compatible single final scale vector, uniform channel weights are used instead.

For each quantization group $G$, define the normalized importance

$$
\alpha_t=\frac{|\gamma_t|}{\max_{u\in G}|\gamma_u|},\qquad t\in G,
$$

with $\alpha_t=1$ throughout an all-zero group. Channels are ordered by their scale magnitudes before constructing quantization groups.

For the FP16 base representation, let $s$ be a stored group scale, $c_t$ a signed integer code, and $q_t=s c_t$ the exact reconstruction. The scale fitter evaluates

$$
e_t(s,c)=\max\bigl(|w_t-q_t|,\;|w_t-\mathrm{RN}_{16}(q_t)|\bigr).
$$

Instead of minimizing unweighted squared weight error, the default progressive head selects scales using a weighted $L_3$ objective:

$$
\mathcal L_p(s,c)=\sum_{t\in G}(\alpha_t e_t(s,c))^p,\qquad p=3.
$$

For INT5, the signed code range is $[-16,15]$. The fitter searches scale candidates and uses iteratively reweighted least-squares proposals, retaining a proposal only if the actual envelope objective improves. This is a practical scale search, not a claim of global optimality. Compared with $p=2$, $p=3$ penalizes large weighted errors more strongly. The intent is to reduce screening uncertainty on important channels and avoid large residual outliers. The objective is independent of the proof; its empirical value must be evaluated through candidate counts and performance.

### 1.3 Norm-scale-aware residual fitting and bound geometry

For a one-bit plane, let $x_t$ be the weight residual remaining before that plane. Its signs follow the residual (with either one-bit sign allowed at zero), and the default scale is fitted by weighted squared error. Before the stored-scale rounding, for a nonzero total channel weight the scale is

$$
\begin{aligned}
a^\star
&=\arg\min_{a\ge 0}\sum_{t\in G}|\gamma_t|^2
       (x_t-a\,\operatorname{sign}(x_t))^2\\
&=\frac{\sum_{t\in G}|\gamma_t|^2|x_t|}
        {\sum_{t\in G}|\gamma_t|^2}.
\end{aligned}
$$

The scale is clipped to the supported finite range and stored in FP16; an all-zero weighting group uses the unweighted mean absolute residual. The next residual plane is fitted after subtracting this reconstruction. Unlike the base scale search, the default one-bit fitter uses a weighted $L_2$ objective.

The certificate independently balances the hidden and residual norms. Let $\sigma_t$ be the root mean square of the actual initial residual envelope across vocabulary rows. Its diagonal scaling is chosen proportional to

$$
d_t\propto\sqrt{|\gamma_t|/\sigma_t},
$$

with positive floors, geometric-mean normalization, clipping to $[1/16,16]$, and rounding to powers of two. This is a data-free balancing heuristic, not a learned transformation of the model. The bound uses the identity

$$
h^\top r=(h/d)^\top(d\odot r).
$$

Thus the weighted $L_3$ base objective and norm-aware grouping help tighten the intervals, while the actual runtime guarantee still follows from group-wise $L_2$ Cauchy–Schwarz with the true hidden state and stored weights (Section 2.3). No calibration data or assumption about the distribution of hidden states is required for that guarantee.

The normalization proxy, objective and diagonal apply to the progressive quantized path. Native compact head paths do not require this quantization.

## 2. Conditional candidate-containment certificate

The following derivation describes the primary FP16 path. The guarantee is candidate containment for each hidden state, including all boundary ties, under the arithmetic assumptions stated below. It is not a proof of all opaque GPU arithmetic or of BF16 reduced-precision accumulation.

### 2.1 Arithmetic model

Let $h$ be a finite FP16 hidden state, $w_i$ the original FP16 vocabulary row, and $z_i$ the finite FP16 logit produced by the full native projection. The proof assumes normal FP32 round-to-nearest arithmetic (or corresponding FP32 FMA), with at most $2D+2$ roundings along any product-to-output path, followed by FP16 round-to-nearest-even. It excludes additional lower-precision reductions, operand flushing or undocumented arithmetic that violates this model, and overflow. The Humming coarse projection independently assumes the same accumulation model, with each decoded base operand either the exact stored integer times its FP16 scale or that product rounded to FP16. Both paths require finite intermediates and exclude undocumented arithmetic outside these assumptions.

Set $u=2^{-24}$, $n=2D+2$, assume $nu<1$, and define

$$
\gamma_n=\frac{nu}{1-nu}.
$$

Under the stated model, the standard product-of-rounding-errors bound gives a native pre-rounding error no greater than

$$
E_i=\gamma_n\lVert h\rVert_2\lVert w_i\rVert_2.
$$

The same form applies to the approximate dot product using the norm of its permitted decoded operands. These are conservative analytical bounds, not tolerances fitted to benchmark outcomes.

### 2.2 Initial interval

For a finite FP16 coarse logit $c_i$, a conservative bound on its inverse rounding cell is

$$
\rho(c_i)=|c_i|2^{-10}+2^{-25}.
$$

Let $q_{it}$ denote the exact dyadic value decoded from a stored integer and FP16 scale. The actual base operand $\widetilde q_{it}$ may equal $q_{it}$ or $\mathrm{RN}_{16}(q_{it})$. Define an upper bound

$$
Q_i\ge\left\|\bigl(\max(|q_{it}|,|\mathrm{RN}_{16}(q_{it})|)\bigr)_t\right\|_2.
$$

Define

$$
B_i=\gamma_n\lVert h\rVert_2 Q_i+\rho(c_i).
$$

An enclosure for the unrounded approximate dot product is

$$
[A_{i,0}^{-}, A_{i,0}^{+}]=[\mathrm{RD}(c_i-B_i), \mathrm{RU}(c_i+B_i)]
$$

where RD and RU denote downward and upward rounding. Nonnegative radii and norms are evaluated with outward rounding.

### 2.3 Residual correction and weighted error bounds

The runtime evaluates each accessed residual plane with directed products and reductions and adds the resulting interval to the preceding dot-product interval. The resulting $[A_{i,j}^-,A_{i,j}^+]$ encloses the dot product of $h$ with the actual decoded base plus the first $j$ residuals.

To cover either decoded base representation, define the elementwise residual envelope

$$
e_{i,j,t}=\max\left(
\left|w_{it}-q_{it}-\sum_{\ell=1}^{j}r_{it}^{(\ell)}\right|,
\left|w_{it}-\mathrm{RN}_{16}(q_{it})-\sum_{\ell=1}^{j}r_{it}^{(\ell)}\right|
\right).
$$

Let $d_t$ be the positive, bounded power-of-two diagonal associated with channel $t$. The groups form a disjoint partition of the hidden dimension. For each group $G$, define upward bounds

$$
H_G\ge\lVert(h_t/d_t)_{t\in G}\rVert_2,\qquad R_{i,j,G}\ge\lVert(d_t e_{i,j,t})_{t\in G}\rVert_2.
$$

Group-wise Cauchy–Schwarz gives

$$
\begin{aligned}
\left|h^\top(w_i-q_i^{(j)})\right|
&\le \sum_G \left\|(h_t/d_t)_{t\in G}\right\|_2
             \left\|(d_t(w_{it}-q_{it}^{(j)}))_{t\in G}\right\|_2\\
&\le \sum_G H_G R_{i,j,G}=R_{i,j}.
\end{aligned}
$$

Here $q_i^{(j)}$ refers to the actual permitted decoded base plus its residuals. Including $E_i$, an interval for the native FP16 output is

$$
\begin{aligned}
b_{i,j}&=\mathrm{RU}(R_{i,j}+E_i),\\
L_{i,j}&=\mathrm{RN}_{16}\bigl(\mathrm{RD}(A_{i,j}^{-}-b_{i,j})\bigr),\\
U_{i,j}&=\mathrm{RN}_{16}\bigl(\mathrm{RU}(A_{i,j}^{+}+b_{i,j})\bigr).
\end{aligned}
$$

The implementation rounds the radius sum upward and intersects each newly constructed interval with previous valid intervals. Intersection preserves containment and ensures that refinement cannot widen the surviving interval. The arithmetic used to evaluate the bounds is outward-rounded.

### 2.4 Safe threshold and theorem

Let $S$ be a set of at least $k$ distinct seeds. In the FP16 implementation, each seed's partial-GEMM result $s_i$ supplies a conservative interval for the native logit using radius $2E_i+\rho(s_i)$. The two accumulation-error terms account for both the partial and full GEMM. A lower endpoint is

$$
L_i^{\mathrm{seed}}=\mathrm{RN}_{16}\bigl(\mathrm{RD}(s_i-\mathrm{RU}(2E_i+\rho(s_i)))\bigr).
$$

Thus the threshold construction does not require an assumption that the seed output already equals the full output bit for bit; it requires the stated arithmetic model for both operations.

Let $T$ be the $k$-th largest seed lower endpoint and let $\tau$ be the $k$-th largest native logit over the entire vocabulary. Then

$$
T\le\mathrm{kth}_{i\in S}z_i\le\tau.
$$

For any token with $U_i<T$, containment implies

$$
z_i\le U_i<T\le\tau.
$$

Consequently, it cannot belong to the native top-$k$ support. Retaining all IDs with $U_i\ge T$, together with the seeds, preserves every native top-$k$ candidate, including all boundary ties. Invalid intervals, invalid candidate lists and nonfinite values cause fallback rather than unsafe pruning.

If fewer than $k$ seeds are available, a safe cutoff can instead be obtained from the $k$-th largest lower endpoint over the full initial interval set.

The result is a **conditional candidate-containment theorem**. It does not by itself prove that the retained logits computed by an opaque GPU GEMM are bit-identical to the full reference.

## 3. Sampling and fallback

The surviving candidates are recomputed from the original 16-bit weights. Partial and full GEMMs are mathematically equivalent for each retained row, but their floating-point implementations need not be bit-identical. LightHead qualifies the native-precision recomputation against the original vLLM head before enabling an accelerated shape. This qualification is empirical rather than a proof for all possible inputs.

The compact sampler applies finite top-$k$ and top-$p$ filtering to the recomputed logits, using the original token IDs, request seeds, token positions and native vLLM random-number helper. Candidate containment alone is not sufficient to prove a top-$p$ decision: the compact filtering certificate also checks that numerical uncertainty does not change the remove/keep boundary. The sampling reference for the serving path is the installed native vLLM sampler; compact filtering is qualified against it, with Native fallback for inconclusive cases. Earlier PyTorch-reference audits are distinct.

**Fallback is part of the correctness design.** If screening is invalid, the candidate set exceeds a qualified capacity, or a sampling decision cannot be certified, LightHead takes a reference-compatible fallback rather than truncating the candidate set or accepting an uncertified result. Depending on the path, this can use dense filtering of retained candidates or require full original-precision recomputation and reference sampling. Unsupported requests bypass acceleration. In particular, stochastic top-p-only sampling without finite top-$k$ is not accelerated; greedy decoding uses the effective top-1 contract.

Eligible batches use the qualified LightHead sampler; bypassed batches retain the original native path. Agreement is conditional on the actual sampler and projection qualification.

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

The final server-mode experiment compares Stock native Triton top-k/top-p
against LightHead, using Spec-Bench HTTP requests with stochastic target
sampling (temperature 0.6, top-k 20, top-p 0.95). Five Qwen checkpoints,
TP1/TP2, plain/speculative and concurrency 1/8/16/32 form 80 paired
conditions. LightHead improves 76/80 conditions, with a geometric mean
throughput gain of 5.65%; plain decoding alone improves 39/40 conditions
(geometric mean +7.03%). The peak is +20.11% on Qwen3.5-4B TP1 at C1.
Qwen4 TP2 MTP was remeasured after correcting device-route qualification
(commit `94b0a96`), using the original Stock results; its gains are +4.93%,
+1.55%, +2.73%, and +3.24% across C1/8/16/32. Qwen3.8 TP2 MTP and Qwen3.5-4B TP1 EAGLE3 were also remeasured after
route fixes, with 16 requests at C1 in both arms. The other 17 rows
remain from the original matrix. These are single-repeat measurements,
not confidence intervals; MTP reruns are throughput-only. For all values, experimental
flags and reproducibility, see [BENCHMARKS.md](BENCHMARKS.md).

On DGX Spark (GB10), a separate single-GPU measurement on commit `f56227b`
shows gains in all 16 reported Qwen3.5-4B/9B plain and EAGLE3 conditions,
from +1.0% to +47.3%. See the [GB10 results](BENCHMARKS.md#results-nvidia-dgx-spark-gb10)
for the full table. This is a throughput measurement, not an additional
same-state correctness audit.

### 4.3 Same-state verification

In an earlier TP1 reference-profile experiment, the full original vLLM head and LightHead were evaluated using identical hidden states and sampling inputs. All 36,864 sampled tokens matched, with zero observed detailed head audit errors and 99.00% fast-path coverage (36,497/36,864). The audit includes candidate containment, retained native-logit bit equality and filtered-logit equality. It does not compare irrelevant logits that are intentionally not recomputed. This experiment is separate from the timed E2E benchmark.

The subsequent Qwen3.5-4B TP1 EAGLE3 Native compact mapped draft audit
passed 2,560 target steps (37,888 rows) and 29,310 draft rows, with zero
mismatched steps in both paths. This test compares the same-state Native
reference and does not establish universal bitwise equivalence.

## 5. Conclusion

LightHead uses low-bit arithmetic to search, not to approximate the final sampling logits. The INT5 projection and three one-bit residual refinements progressively eliminate irrelevant candidates, while original-precision recomputation and fallback preserve reference-compatible sampling under the stated numerical conditions. The five-model L40S HTTP benchmark demonstrates benefits across most measured conditions, particularly small/mid-sized models and ordinary decoding. The DGX Spark measurements further demonstrate gains on a single-GPU platform. Earlier same-state agreement tests are separate from the throughput matrix. The analytical guarantee concerns candidate containment; bitwise GEMM equivalence and E2E reproducibility remain empirically evaluated properties.

See [README](../README.md), [benchmarks and correctness checks](BENCHMARKS.md), and the [tensor parallel correctness contract](../lighthead/integration/tensor_parallel/PROOF.md).

## Appendix A. Numerical details

### A.1 Constructing conservative metadata

The error envelopes in Section 2.3 are derived from the actual packed integer codes and stored FP16 scales. These values, the original FP16 weights, and the signed residual planes are dyadic rationals. In the supported bounded FP16 representation, their sums and differences are multiples of $2^{-24}$. When their magnitudes are below $2^{23}$, the integer coefficients have fewer than 48 significant bits, so the differences can be computed exactly in binary64. Nonfinite operands or values outside the supported range are not certified.

The diagonal is a power of two with $1/16\le d_t\le16$. Scaling by $d_t$ or its reciprocal is exact in the supported range when represented in FP32. Nonnegative residual magnitudes are rounded upward to FP32 before constructing each norm bound:

$$
R_{i,j,G}\ge \sqrt{\sum_{t\in G}(d_t e_{i,j,t})^2}.
$$

For nonnegative summands, rounding every product, sum and square root upward preserves this inequality by monotonicity. The same method bounds the hidden and weight norms. Masked padding contributes no term. The quantization objective may improve the tightness of these bounds, but correctness does not depend on the quality of that objective.

### A.2 Outward rounding

For any finite supported exact operation on floating-point operands,

$$
\mathrm{RD}(a\circ b)\le a\circ b\le\mathrm{RU}(a\circ b).
$$

A directed reduction encloses the exact sum inductively: adding two lower endpoints and rounding downward gives a lower endpoint for their sum, and rounding the sum of upper endpoints upward gives an upper endpoint. A residual sign multiplied by a finite FP16 scale is exactly representable in FP32; the product with a finite FP16 hidden element has at most 22 significant bits and is representable in FP32. Directed arithmetic also encloses these products and their reductions.

Round-to-nearest conversion to FP16 is monotone on finite values. Hence, if $a\le z^\ast\le b$ for the native pre-rounding value,

$$
\mathrm{RN}_{16}(a)\le\mathrm{RN}_{16}(z^\ast)\le\mathrm{RN}_{16}(b).
$$

This justifies the endpoint conversion in Section 2.3 for the FP16 output, not for an unrounded real-valued output. Overflow, nonfinite endpoints and invalid intervals must fail closed.

### A.3 What the certificate proves

The candidate theorem requires only valid intervals and a conservative threshold. Neither kernel-name identity nor a finite number of agreement tests proves that an opaque GPU GEMM satisfies the arithmetic model for every possible input. If an interval for a retained logit has identical nonzero finite FP16 endpoint bit patterns and its recomputed value matches those bits, bit equality follows under that model; signed zero and ambiguous endpoints do not admit this argument. Such a rounding-cell check is stronger than empirical native-GEMM qualification and is not assumed for every optimized route. The observed correctness results and the conditional mathematical guarantee must therefore be reported separately.
