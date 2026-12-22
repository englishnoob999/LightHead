"""Fixed collective graph dispatch for ordinary TP2; no GPU dependencies."""
STRATEGY='full_gather_graph'

def select_graph(m,shapes,dispatch=None):
    """Dispatch by replicated scheduler M, never local eligibility."""
    if not shapes:raise ValueError('no graph shapes')
    return (dispatch or {}).get(m,m if m in shapes else min(shapes))
