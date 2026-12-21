"""TP1 offline driver; same prompts, seed, wave lengths and engine settings as TP2.
All diagnostics cross named RPC outside timed generation. No callable serialization.
"""
import json
from pathlib import Path
from lighthead.integration.runtime_compat import ReferencePrecisionWorkerExtension

EXTENSION_CLASS='lighthead.integration.vllm.offline.LightHeadTP1WorkerExtension'
class LightHeadTP1WorkerExtension(ReferencePrecisionWorkerExtension):
    def lighthead_tp1_flush_diagnostics(self,reset=False):
        from .live import flush_worker
        return flush_worker(bool(reset))

def lengths(count,length,staggered):
    return [max(1,(j+1)*length//count) if staggered else length for j in range(count)]

def engine_args(a,tp=1):
    c=a['concurrency'];max_len=a.get('max_model_len') or max(1024,a['input_len']+max(a['output_len'],a.get('warmup_output_len',a.get('warmup',64)))+32)
    kw=dict(model=a['model'],dtype=a.get('dtype','half'),tensor_parallel_size=tp,pipeline_parallel_size=1,linear_backend=a['linear_backend'],enable_prefix_caching=False,async_scheduling=False,generation_config='vllm',max_num_seqs=c,max_num_batched_tokens=max(1024,c*a['input_len']),max_model_len=max_len,gpu_memory_utilization=a['gpu_memory_utilization'],kv_cache_memory_bytes=a['kv_cache_memory_bytes'],compilation_config=dict(mode=0,cudagraph_mode='FULL_DECODE_ONLY',decode_cudagraph_capture_request_sizes=sorted(set(list(range(1,min(c,8)+1))+[c]))))
    # Offline workloads contain only token IDs, never media or precomputed
    # multimodal embeddings. Gemma4 forces unchunked MM input, so its
    # unused encoder budget can exceed the text batch budget (e.g. C=1).
    # Keep the same text scheduling budget for stock, speed, Qrita and
    # same-state evaluation; disable the unused modalities for Gemma4.
    config_path=Path(a['model'])/'config.json'
    if config_path.is_file():
        config=json.loads(config_path.read_text(encoding='utf-8'))
        if config.get('model_type')=='gemma4' or any(isinstance(config.get(k),dict) for k in ('vision_config','audio_config','video_config')):
            kw['language_model_only']=True
    if a.get('trust_remote_code',False):kw['trust_remote_code']=True
    return kw
