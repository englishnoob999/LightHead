"""CPU reference for the conservative greedy interval winner predicate."""
import math

def certified_winner(ids, lower, upper, *, expected_count=None, limit=512):
    """Return a winner only if every possible stock logit vector agrees."""
    count=len(ids)
    if (not count or count>limit or len(lower)!=count or len(upper)!=count
            or (expected_count is not None and count!=expected_count)
            or len(set(ids))!=count
            or any(i<0 or i>=2147483647 for i in ids)
            or any(not math.isfinite(l) or not math.isfinite(u) or l>u
                   for l,u in zip(lower,upper))):
        return None
    best=max(lower)
    winner=min(i for i,l in zip(ids,lower) if l==best)
    if any(i!=winner and (u>best or (u==best and i<winner)) for i,u in zip(ids,upper)):
        return None
    return winner
