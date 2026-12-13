"""TP2 strategy definitions; no GPU dependencies."""
STRATEGIES=('representative','single_gather_graph','single_gather','local_topk','rank0_refinement','distributed_refinement','full_gather','full_gather_graph','support_gather','support_gather_graph')
GRAPH=('single_gather_graph','full_gather_graph','support_gather_graph')
SYNC=GRAPH+('single_gather','full_gather','support_gather')
DYNAMIC=('representative','single_gather','local_topk','distributed_refinement','full_gather','support_gather','full_gather_graph','support_gather_graph')

def select_graph(m,shapes):
    """Dispatch by replicated scheduler M, never local eligibility."""
    if not shapes:raise ValueError('no graph shapes')
    return m if m in shapes else min(shapes)

def packet_geometry(strategy,cap,k,wire_capacity):
    if strategy.startswith('full_gather'):return cap,False
    if strategy.startswith('support_gather'):
        if not k<=wire_capacity<=cap:raise ValueError('support wire capacity must be between top-k and rescore capacity')
        return wire_capacity,True
    if strategy in ('single_gather','single_gather_graph','representative','local_topk'):return k,False
    return cap,False
