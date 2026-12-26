"""Opt-in startup ordering experiment for ordinary TP2 serving."""
from functools import wraps
import inspect


def fixed_kv_bytes(runner):
    config=getattr(runner,'cache_config',None) or getattr(getattr(runner,'vllm_config',None),'cache_config',None)
    size=getattr(config,'kv_cache_memory_bytes',None)
    if not isinstance(size,int) or isinstance(size,bool) or size<=0:
        raise RuntimeError('TP2 late init requires explicit positive kv_cache_memory_bytes')
    return size


def install_post_capture(runner_cls,pending,initialize,*,memory_info,synchronize,rank,cut_stage=None):
    """Initialize once after the REAL decoder capture, never during profiling.

    The original graph-size result belongs to vLLM. Report extra head memory
    separately; this experiment requires a fixed KV cache size.
    """
    old=runner_cls.capture_model
    param=inspect.signature(old).parameters.get('profile_only')
    if param is None or param.kind!=inspect.Parameter.KEYWORD_ONLY:
        raise RuntimeError('TP2 late init requires capture_model(*, profile_only=...)')
    @wraps(old)
    def capture(self,*,profile_only=False):
        target=pending.get('runner') is self and not profile_only
        manager=getattr(self,'cudagraph_manager',None) if target else None
        if target and (manager is None or not manager.needs_capture()):
            raise RuntimeError('TP2 late init requires a real decoder CUDA Graph capture')
        result=old(self,profile_only=profile_only)
        if target:
            synchronize(self.device)
            before=memory_info(self.device)[0]
            shapes=initialize(self)
            synchronize(self.device)
            after=memory_info(self.device)[0]
            if not shapes and cut_stage is None:
                raise RuntimeError('TP2 late init did not qualify device fallback graphs')
            pending.pop('runner',None)
            if cut_stage is not None:
                print(f'[LightHead] TP2 startup cut rank={rank()} reached={cut_stage} M={sorted(shapes)}; extra_reserved_bytes={max(0,before-after)}; after model capture',flush=True)
            else:
                print(f'[LightHead] TP2 late init rank={rank()} ready M={sorted(shapes)}; extra_reserved_bytes={max(0,before-after)}; after model capture',flush=True)
        return result
    runner_cls.capture_model=capture


def release_initialized_head(state,torch,device,baseline):
    """Discard LH-owned acceleration resources, retaining Stock runner and NCCL group.

    Only called by the explicit Stock-only diagnostic after the actual model
    capture. The caller must never re-enable accelerated dispatch.
    """
    import gc
    shapes=tuple(sorted(state.get('device_fallbacks',{})))
    if not shapes:raise RuntimeError('TP2 release control requires qualified device graphs')
    torch.cuda.synchronize(device)
    before=torch.cuda.memory_allocated(device)
    reserved_before=torch.cuda.memory_reserved(device)
    free_before=torch.cuda.mem_get_info(device)[0]
    # Whitelist model reference, CPU admission state, metadata and the
    # dedicated group. Never hold a path/graph/head/sampler/backend reference.
    keep={k:state[k] for k in ('runner','rank','m','policy','device_policy','counts',
        'meta','key','device_schedule','graph_group') if k in state}
    state.clear()
    state.update(keep,paths={},dispatch={},shapes={},verification=None,
                 released_device_shapes=shapes)
    state['meta']['ready']=False
    state['meta']['released_for_stock_control']=True
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    after=torch.cuda.memory_allocated(device)
    reserved_after=torch.cuda.memory_reserved(device)
    free_after=torch.cuda.mem_get_info(device)[0]
    added=max(0,before-baseline)
    released=max(0,before-after)
    if added<=0 or released<=0:
        raise RuntimeError(f'TP2 release control no allocation release: added={added} released={released}')
    fraction=100*released/added
    status='complete' if fraction>=80 else 'partial'
    state['meta']['release_status']=status
    print(f"[LightHead] TP2 released Stock rank={state['rank']} ready M={list(shapes)}; release_status={status} release_pct={fraction:.2f} "
          f"baseline_allocated_bytes={baseline} before_allocated_bytes={before} after_allocated_bytes={after} "
          f"released_allocated_bytes={released} reserved_before={reserved_before} reserved_after={reserved_after} "
          f"free_before={free_before} free_after={free_after}",flush=True)
    return shapes
