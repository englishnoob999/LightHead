"""Diagnostic-only Stock model with the extra TP2 NCCL group initialized."""
from functools import wraps
import inspect


def after_capture(runner, create_group, *, rank, graph_mode=False):
    """Preserve the original model graph and keep the initialized group alive.

    No LightHead head tensors or runtime collectives; graph mode retains
    validated synthetic graphs only.
    """
    cls=type(runner)
    original=cls.capture_model
    param=inspect.signature(original).parameters.get('profile_only')
    if param is None or param.kind!=inspect.Parameter.KEYWORD_ONLY:
        raise RuntimeError('NCCL group control requires capture_model(*, profile_only=...)')
    state={}
    @wraps(original)
    def capture(self,*,profile_only=False):
        target=self is runner and not profile_only and 'group' not in state
        if target and not self.cudagraph_manager.needs_capture():
            raise RuntimeError('NCCL group control requires actual decoder capture')
        ret=original(self,profile_only=profile_only)
        if target:
            state['group']=create_group(self)
            if graph_mode:
                n=len(state['group'][1])
                if not n:raise RuntimeError('NCCL graph control retained no graphs')
                print(f'[LightHead] TP2 NCCL graph control rank={rank} ready graphs={n}; Stock sampler only',flush=True)
            else:
                print(f'[LightHead] TP2 NCCL group control rank={rank} ready; Stock sampler only',flush=True)
        return ret
    cls.capture_model=capture
    return state


def capture_control_graph(torch,dist,device,rank,group,m,*,collective,nodes):
    """Capture and verify tiny graphs; no model weights or head buffers."""
    from lighthead.integration.graph_runtime.lifecycle import warmup_stream,eager_branch,capture_branches
    threshold=torch.empty((m,),device=device,dtype=torch.float32)
    wire=torch.full((m*39,),rank+1,device=device,dtype=torch.int64)
    gathered=torch.empty((2*m*39,),device=device,dtype=torch.int64)
    pred=torch.ones((),device=device,dtype=torch.bool)
    work=torch.zeros((),device=device,dtype=torch.int32)
    def execute(if_body):
        if collective:
            threshold.fill_(rank+1)
            dist.all_reduce(threshold,op=dist.ReduceOp.MAX,group=group)
        for i in range(nodes):
            if collective and i==nodes//2:
                dist.all_gather_into_tensor(gathered,wire,group=group)
            if_body(pred,lambda:work.add_(1))
    with warmup_stream(device):
        for _ in range(3):execute(eager_branch)
    graph=torch.cuda.CUDAGraph()
    with capture_branches(graph) as if_body:execute(if_body)
    for enabled in (True,False):
        pred.fill_(enabled);work.zero_();graph.replay()
        torch.cuda.synchronize(device)
        if int(work.item())!=(nodes if enabled else 0):
            raise RuntimeError('NCCL graph control conditional replay mismatch')
        if collective and (not torch.all(threshold==2).item() or not torch.all(gathered[:m*39]==1).item() or not torch.all(gathered[m*39:]==2).item()):
            raise RuntimeError('NCCL graph control captured collective mismatch')
    # Retain every input/output pointer for the lifetime of the graph.
    return graph,threshold,wire,gathered,pred,work


def install(runner,torch,rank,*,capture_graphs=False):
    import torch.distributed as dist
    from lighthead.integration.tensor_parallel.late_init import fixed_kv_bytes
    fixed_kv_bytes(runner)
    def create_group(self):
        from lighthead.integration.tensor_parallel.collective_graph import new_graph_group
        from lighthead.integration.graph_runtime.lifecycle import warmup_stream
        device=self.device
        torch.cuda.synchronize(device)
        group=new_graph_group(rank)
        # NCCL new_group can be lazily initialized. Warm the same types of
        # collective used by the ordinary global-cutoff TP2 path.
        with warmup_stream(device):
            threshold=torch.empty((1,),device=device,dtype=torch.float32)
            wire=torch.full((39,),rank+1,device=device,dtype=torch.int64)
            gathered=torch.empty((78,),device=device,dtype=torch.int64)
            for _ in range(3):
                threshold.fill_(rank+1)
                dist.all_reduce(threshold,op=dist.ReduceOp.MAX,group=group)
                dist.all_gather_into_tensor(gathered,wire,group=group)
        torch.cuda.synchronize(device)
        if float(threshold.item())!=2.0 or not torch.equal(gathered,torch.tensor([1]*39+[2]*39,device=device,dtype=torch.int64)):
            raise RuntimeError('NCCL group control warmup collective mismatch')
        if not capture_graphs:return group
        # Approximate the persistent count of regular and device-rescue
        # graphs in the ordinary TP2 path, without allocating actual head data.
        sc=getattr(self,'scheduler_config',None) or self.vllm_config.scheduler_config
        max_m=int(sc.max_num_seqs)
        shapes=list(range(1,min(16,max_m)+1))+([max_m] if max_m>16 else [])
        graphs=[]
        for m in shapes:
            graphs.append(capture_control_graph(torch,dist,device,rank,group,m,collective=True,nodes=8))
            graphs.append(capture_control_graph(torch,dist,device,rank,group,m,collective=False,nodes=4))
        return group,graphs
    return after_capture(runner,create_group,rank=rank,graph_mode=capture_graphs)
