"""Opt-in startup ordering experiment for ordinary TP2 serving."""
from functools import wraps
import inspect


def fixed_kv_bytes(runner):
    config=getattr(runner,'cache_config',None) or getattr(getattr(runner,'vllm_config',None),'cache_config',None)
    size=getattr(config,'kv_cache_memory_bytes',None)
    if not isinstance(size,int) or isinstance(size,bool) or size<=0:
        raise RuntimeError('TP2 late init requires explicit positive kv_cache_memory_bytes')
    return size


def install_post_capture(runner_cls,pending,initialize,*,memory_info,synchronize,rank):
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
            if not shapes:
                raise RuntimeError('TP2 late init did not qualify device fallback graphs')
            pending.pop('runner',None)
            print(f'[LightHead] TP2 late init rank={rank()} ready M={sorted(shapes)}; extra_reserved_bytes={max(0,before-after)}; after model capture',flush=True)
        return result
    runner_cls.capture_model=capture
