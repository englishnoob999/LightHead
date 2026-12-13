# v117: conditional certificate, arithmetic contract, and limits

## 0. Scope

Unbiased, non-sharded FP16 LM head, finite FP16 input/weights, finite native
FP16 logits, finite top-k (1 <= k <= seed_count <= 256), no penalties, logits
processors, temperature, or sampler in this standalone benchmark. Retain all
boundary ties. M is arbitrary within the supported static shape range; norms
and certificates are independent for every input. Unsupported data/layouts
are rejected; the benchmark does not install or modify a vLLM plugin.

This is NOT a formal verification of NVIDIA Tensor Core / cuBLAS / Humming.
PTX ISA specifies accumulation precision constraints for MMA but leaves order,
rounding and subnormal handling unspecified. Do not infer the RN model from
kernel name identity or a finite collection of bit equality tests.

Two explicit assumptions are separate:

* A_stock (`--assume-native-rn`): native full F.linear uses original FP16
  operands with no flushing/changing of half operands, FP32 normal RN products
  and additions (or RN FMA), at most 2D+2 roundings along each product-to-sum
  path, and final binary16 RN-even. No additional intermediate low-precision
  reductions. No overflow. Zero sign need not follow real arithmetic.
* A_humming (`--assume-humming-rn`): coarse Humming output is binary16 RN-even
  of an FP32 dot product satisfying the same path-length model, with each
  decoded operand equal to the exact stored signed integer times its FP16
  scale OR that value rounded to binary16 RN-even. No bias, extra scaling,
  approximate multiplication, or flushing of half subnormal operands.

`--base-mode directed` avoids A_humming: the Humming result is used only for
choosing distinct seed IDs. The coarse dot interval is computed independently
from the exact stored-code/scale values. This is a deliberately slow oracle
route, with a dense FP32 copy of the decoded base. Both modes still depend on
A_stock to enclose the opaque native result. Without A_stock, no claim of
bit-exact optimized execution is made; use the original stock operation.
The software pack/unpack and dequant checks do not prove transformed hardware
arithmetic. The stated model must be qualified and challenged per runtime.

## 1. Exact payload and metadata

The strict builder reuses the *quantization objective*, not old metadata.
The original FP16 elements, FP16 scales, and signed integer codes are exact
dyadic rationals. With up to 7 base bits, <= 3 residual planes, each with <= 2
bits, their sums/differences are integer multiples of 2^-24 and have magnitude
less than 2^23. Thus their integer coefficients have < 48 significant bits;
all residual construction arithmetic is exactly representable in binary64.
For each base operand q, the envelope covers q and RN16(q) elementwise.
At stage j the componentwise envelope is

    e_j = max(|w - q - sum_l r_l|, |w - RN16(q) - sum_l r_l|).

If a base element uses either representation, its residual magnitude is
bounded by e_j. Nonnegative e_j is converted to FP32 with rounding upward
(conditional nextafter if the cast lies below the exact binary64 value).
The actual packed payload is decoded and checked for every chunk. No
activation statistics or fitted proxy are used for the proof itself.

For each disjoint group G in permuted channel order, set R_j,G to an upper
bound on ||e_j,G||_2. QN bounds the norm of max(|q|, |RN16(q)|); WN bounds
||w||_2. Norms use mul.rp.f32, add.rp.f32 at every reduction node and
sqrt.rp.f32. Zero padding only adds zero. Every nonnegative norm is an
upper bound by monotonicity. The input uses the same grouping. The proof
uses an unweighted contiguous partition, not the old learned diagonal or
its rounded division. This may change candidate counts independently of
arithmetic strictness.

## 2. Directed arithmetic

For each explicit operation x op y, ad/md <= exact <= au/mu, with PTX
add.rm/rp and mul.rm/rp (no .ftz). Reductions use custom directed add at
every node, and cannot turn into RN sums. Order need not be fixed: a tree
of directed sums enclosing all leaves once gives an enclosure for any
parenthesization, including signed leaves. FP fusion is disabled on the
new numerical kernel launches. Binary16 endpoints use explicit RN-even;
this conversion is monotone, so rounding both valid real endpoints to
nearest still encloses a binary16 RN-even output. It is NOT appropriate
to RN-round arbitrary real interval endpoints if the target is a real value.

## 3. Initial interval (fast, conditional on A_humming)

Let u = 2^-24, n = 2D+2, gamma_n = n*u/(1-n*u). The implementation computes
gamma as an exact rational and rounds it upward to FP32. Under the declared
normal RN model the standard product-of-(1+delta) bound yields

    |s_hat - h^T q_actual| <= gamma_n sum |h_i q_actual_i|
                           <= gamma_n HN QN.

Here n is a conservative upper bound on the number of roundings along a
product-to-sum path, not an empirically fitted multiplier. For a finite
observed half center c, the binary16 inverse RN rounding cell has radius
at most |c|*2^-10 + 2^-25 (covers subnormals and the max-finite cell). This
bound follows from binary16 spacing, and is deliberately conservative.
All products and additions of these nonnegative terms are rounded up.
The initial interval for the *unrounded approximate dot* is

    ZL_0 = RD(c - (gamma_n HN QN + inverse_cell_radius)),
    ZH_0 = RU(c + (gamma_n HN QN + inverse_cell_radius)).

In directed base mode, explicitly reduce the products of h and exact q
with downward and upward rounding instead. No inverse-cell or Humming
accumulation assumption is needed in that mode. The envelope still covers
both q representations, making it conservative for exact q.

## 4. Residual stages and native interval

For each retained row, construct its stored signed plane operand exactly
in FP32 (<= 2-bit code, FP16 scale). Compute its dot interval by directed
multiplication and directed reduction, and accumulate lower/upper with
ad/au. This yields ZL_j <= h^T(q_actual + sum r_l) <= ZH_j. There is no
extra fitted residual epsilon; accumulation error is already enclosed.

By group Cauchy-Schwarz:

    |h^T(w - q_actual - sum r_l)| <= sum_G H_G R_j,G = R_j.

Under A_stock, stock pre-rounding error is at most E = gamma_n HN WN.
All of R_j and E are computed upward. Hence the native half value is in

    [ RN16(RD(ZL_j - RU(R_j+E))), RN16(RU(ZH_j + RU(R_j+E))) ].

Intersect this with previous native intervals. Both enclose the same
native value; the intersection does too. Pruned rows retain their last
valid interval. Invalid/overflow/nonfinite intervals set a device flag;
no fast result may escape with this flag. One stage per launch replaces
nested fusion, for simpler independent auditing and bounded loops.

## 5. Threshold and Top-k theorem

Seeds can be arbitrary distinct vocabulary IDs. For each, compute an
independent directed dot interval using the original FP16 weights, add
A_stock's error envelope, and RN16 the two endpoints. No assumption
about partial native GEMM equality is required for the seed threshold.
If S has >= k distinct IDs, the kth-largest lower endpoint T is <= the
kth-largest actual logit in S, which is <= the global kth logit tau.
Thus U_i < T implies z_i < tau; all rows with U_i >= T are kept, along
with seeds. Equality is NOT pruned. This proves containment of every
native top-k boundary tie conditional on the above arithmetic contracts.

## 6. Partial output: two distinct policies

* `qualified`: compare native full and partial shape kernel names, eager
  and Graph bits on qualification probes. Then recompute candidate logits
  with partial F.linear. Audit real inputs. This remains empirical, even
  though candidate containment has a conditional mathematical proof.
* `interval`: after partial F.linear, independently calculate the native
  interval of EVERY retained row using its original FP16 weights and
  directed dot reductions. Accept only if both FP16 endpoints have the
  same bit pattern, nonzero, and equal the computed partial logit. Under
  A_stock this implies every accepted retained logit has the same bits as
  native full F.linear; no assumption of partial GEMM bit equality is used
  for that implication. Zero (possible signed-zero ambiguity), nonfinite,
  ambiguous endpoints or mismatch cause whole-batch stock fallback.
  Qualification is retained as a conservative shape filter, not the proof.

The current analytical A_stock error bound can be much larger than half
rounding cells. Interval policy may have very high fallback rates, possibly
100%. It is a correctness experiment, not a promised speed improvement.
Neither policy proves all-output equality if the assumptions are false.

The fast output is a dense masked array (non-candidates = -inf). Full dense
logit equality is not claimed. Top-p without finite top-k, ties in a native
sampler, penalties, sampler RNG and sampling arithmetic need a separate
contract and integration tests; none are certified by this head-only code.

## 7. Tests versus proof

CPU tests use exact rational comparisons for constants, half rounding
boundaries and dyadic arithmetic. GPU smoke checks explicit directed
kernels on synthetic inputs, with rational dot reference and native
comparison. Full evaluation independently checks the actual full native
logits against every stage (eager and a separate stage-audit graph by
default), final graph output, threshold, ID lists and forced fallback.
Optional FP64 diagnostics compare independently computed dot intervals
against ideal and native logit intervals under an FP64 RN model. FP64 BLAS
is not an exact rational oracle, and its ambiguity is counted separately.
Measured checks cannot prove the undocumented native/Humming assumptions.
