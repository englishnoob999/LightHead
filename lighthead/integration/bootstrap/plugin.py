"""Stock vLLM instrumentation shared by LightHead live modes."""
import os,json,functools,inspect
from pathlib import Path
from collections import Counter
import torch
from . import periodic_diagnostics_enabled
INSTALLED=False
PHASE=0
COUNTS=Counter()
QUALITY=[]
LOADED={}
STEPS=0

def flush():
    path=os.getenv('LIGHTHEAD_DIAGNOSTICS_FILE')
    if path:
        p=Path(path);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps({'counts':dict(COUNTS),'loaded':LOADED,'quality':QUALITY,'steps':STEPS},indent=2));tmp.replace(p)

def install():
    global INSTALLED
    if INSTALLED:return
    if os.getenv('LIGHTHEAD_BASE_MODE','stock')!='stock' or os.getenv('LIGHTHEAD_LEGACY_MODE','0')=='1':raise RuntimeError('LightHead requires stock base')
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    periodic=periodic_diagnostics_enabled()
    load=GPUModelRunner.load_model;apply=LogitsProcessor._apply_head;execute=GPUModelRunner.execute_model
    if 'scheduler_output' not in inspect.signature(execute).parameters:raise RuntimeError('scheduler API changed')
    if not {'lm_head','hidden_states','embedding_bias'}<=set(inspect.signature(apply).parameters):raise RuntimeError('logits API changed')
    @functools.wraps(load)
    @torch.inference_mode()
    def load_model(self,*a,**kw):
        result=load(self,*a,**kw)
        LOADED['device']=torch.cuda.get_device_name();LOADED['cap']=list(torch.cuda.get_device_capability())
        flush();return result
    @functools.wraps(apply)
    def apply_head(self,lm_head,hidden_states,embedding_bias=None):
        return apply(self,lm_head,hidden_states,embedding_bias)
    @functools.wraps(execute)
    def execute_model(self,*a,**kw):
        global PHASE,STEPS
        if not hasattr(self,'_lighthead_history'):self._lighthead_history={}
        PHASE=0
        try:return execute(self,*a,**kw)
        finally:
            PHASE=0;STEPS+=1
            if periodic and STEPS%16==0:flush()
    GPUModelRunner.load_model=load_model;LogitsProcessor._apply_head=apply_head;GPUModelRunner.execute_model=execute_model
    if periodic and hasattr(GPUModelRunner,'sample'):
        sample=GPUModelRunner.sample
        @functools.wraps(sample)
        def sample_step(self,*a,**kw):
            try:return sample(self,*a,**kw)
            finally:
                if periodic and STEPS%16==0:flush()
        GPUModelRunner.sample=sample_step
    INSTALLED=True
