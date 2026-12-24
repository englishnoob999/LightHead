# Initial stochastic token sufficient certificate

This is an opt-in extension to the ordinary TP1 FP16 direct-token certificate.
It inherits the existing stock-rounded directed logit enclosure, native
temperature monotonicity, token-ID-keyed Gumbel arithmetic, and the
PyTorch top-k/top-p filter contract. It does not establish bitwise equivalence
for arbitrary sampler backends, accumulation orders, or nonfinite inputs.

Let each vocabulary logit after temperature obey $l_i\le z_i\le u_i$.
The initial screening list is complete: each nonseed omitted from it has
upper endpoint below the certified kth lower bound. Seed IDs are retained
and their intervals are independent bounds. Initial list IDs are checked
for range, membership, uniqueness and interval validity. The fast path
rejects K larger than the seed count.

1. Sort only the S seed lower endpoints into decreasing values
   $b_0,\ldots,b_{S-1}$. The true kth logit is at least $b_{k-1}$.
   Thus every potentially retained token is in the scanned list and has
   $u_i\ge b_{k-1}$. Keep all such candidates, even ties.
2. Choose a tentative winner $w$ among seeds with the largest lower
   Gumbel-noised score, with the installed native RNG for each token ID.
   The lower score must strictly exceed every other possible candidate's
   upper noised score. This prevents any ambiguity from sampling-score ties.
3. Let $r$ be the number of other possible candidates with
   $u_i\ge l_w$. If $r<k$, even the most unfavorable assignment of
   the intervals cannot rank the winner below top-k or make it depend on
   top-k cutoff tie selection. If r is zero it is the unique highest logit;
   the native filter always retains it. Top-p=1 also needs no mass proof.
4. Otherwise consider the ascending top-p cumulative probability at w.
   Among the true first k descending logits, the winner's rank is at most r
   (zero-indexed). Each rank j from r+1 through k-1 is strictly below the
   winner, and its value is at least $b_j$ by seed order-statistic dominance.
   All these tokens survive top-k; any additional cutoff ties can only
   contribute extra prefix mass or are already counted in the suffix bound.
   Using $Z_L=\max_i l_i$ over seeds and
   $Z_U=\max_i u_i$ over possible candidates, the unnormalized prefix
   mass A satisfies

   $$
   A\ge L=\exp(l_w-Z_U)+\sum_{j=r+1}^{k-1}\exp(b_j-Z_U).
   $$

   The remaining suffix mass B satisfies

   $$
   B\le U=\sum_{i\ne w,\ u_i\ge l_w} \exp(\min(u_i-Z_L,0)).
   $$

   The sum is over possible candidates, regardless of whether they will
   actually survive top-k. Equal logits are conservatively counted as
   suffix candidates, regardless of how native sorting orders ties.

   Since $A/(A+B)$ increases with A and decreases with B, the cumulative
   probability at w is at least $L/$L+U$$. Require it to be strictly above
   the native mask cutoff $1-p$. The kernel computes L with downward and
   U with upward directed FP64 reductions, bounds expf error, and applies
   the existing FP32 sum/division/cumsum allowances. This is not an
   approximate top-p threshold. In the implemented inequality, with
   $g=2m2^{-24}$ and the existing underflow allowance, the denominator
   upper bound is evaluated at $L+U$. The ratio
   $A/( (A+B)(1+g)+\text{underflow})$ is still monotone, so evaluating
   it with A=L and B=U remains sufficient.

Any unresolved numerical case runs the original refinement and sampling
path. A proved result is a token only; it is not a valid filtered-logits
packet and must not be exposed to rejection sampling or logprobs.

CPU tests enumerate all interval corners with varied seeds, ranks,
top-p, ties, and noise, plus random interior values. CUDA tests exercise
the actual installed native temperature, FP32/FP64 Gumbel, top-k/top-p,
duplicate IDs, padding, graph replay, Native rescue and forced fallback.
Passing finite tests is evidence, not a proof of the GPU compiler or
unsupported native sampler contracts.
