"""CUDA conditional graph with exact live stock fallback, no hot-path host predicate read."""

def capture_if(graph, pred, body):
    # PyTorch CUDA graph internal binding; capability is checked explicitly.
    if not all(hasattr(graph, k) for k in ('begin_capture_to_if_node','end_capture_to_conditional_node')):
        raise RuntimeError('CUDA conditional node bindings absent in this torch build; run lighthead gpu-info --require-conditional')
    graph.begin_capture_to_if_node(pred.reshape(()))
    try:
        body()
    finally:
        graph.end_capture_to_conditional_node()
