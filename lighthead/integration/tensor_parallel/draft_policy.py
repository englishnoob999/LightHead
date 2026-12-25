"""Pure reference for the TP2 mapped greedy winner and dispatch contract."""
import math


def buckets(max_rows):
    if max_rows<1:raise ValueError('positive draft row limit required')
    return sorted({max_rows,*[1<<i for i in range(max_rows.bit_length()) if (1<<i)<=max_rows]})


def merge_winners(pairs):
    """NaN is -inf; the lowest TARGET vocabulary ID wins ties.

    A shard with no finite or +inf logit contributes (-inf, 0). Token zero
    then also handles the unmapped -inf entries of the original full logits.
    """
    values=[(-math.inf if math.isnan(score) else score,token) for score,token in pairs]
    score=max(s for s,_ in values)
    return 0 if score==-math.inf else min(t for s,t in values if s==score)


def certified_winner(intervals):
    """Return an exact-score winner only when all competing upper bounds lose."""
    if not intervals or len({t for t,_,_ in intervals})!=len(intervals):return None
    if any(t<0 or not math.isfinite(lo) or not math.isfinite(hi) or lo>hi for t,lo,hi in intervals):return None
    exact=[(lo,t) for t,lo,hi in intervals if lo==hi]
    if not exact:return None
    score,t=max(exact,key=lambda st:(st[0],-st[1]))
    if any(other!=t and (hi>score or (hi==score and other<t)) for other,_,hi in intervals):return None
    return score,t
