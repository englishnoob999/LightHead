"""Diagnostic-only Stock model with the extra TP2 NCCL group initialized."""
from functools import wraps
import inspect


def after_capture(runner, create_group, *, rank):
    """Preserve the original model graph and keep the initialized group alive.

    No LightHead head tensors, conditional nodes, or runtime collectives.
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
            print(f'[LightHead] TP2 NCCL group control rank={rank} ready; Stock sampler only',flush=True)
        return ret
    cls.capture_model=capture
    return state


def install(runner,torch,rank):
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
        return group
    return after_capture(runner,create_group,rank=rank)
