"""Bounded, untimed capture of real post-norm decode rows from Stock vLLM V2.

Hook only after engine initialization, never during CUDA graph capture.
A separate file per TP rank makes replicated-input assumptions inspectable.
"""
from pathlib import Path
import functools

EXTENSION_CLASS='lighthead.research.hidden_capture.HiddenCaptureWorker'
_capture=None


class HiddenCaptureWorker:
    def lighthead_capture_start(self,rows):
        global _capture
        import torch
        from vllm.distributed import get_tensor_model_parallel_rank
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
        if _capture is not None:raise RuntimeError('capture already active')
        if int(rows)<1:raise ValueError('positive row limit required')
        old=GPUModelRunner.sample
        rank=get_tensor_model_parallel_rank()
        state=dict(limit=int(rows),count=0,parts=[],old=old,rank=rank)
        @functools.wraps(old)
        @torch.inference_mode()
        def sample(self,hidden_states,input_batch,grammar_output):
            if state['count']<state['limit'] and not torch.cuda.is_current_stream_capturing():
                ib=input_batch
                if ib.num_draft_tokens==0 and grammar_output is None and hidden_states.ndim==2:
                    inds=ib.logits_indices;mapping=ib.expanded_idx_mapping
                    if inds.numel()==ib.num_reqs==mapping.numel():
                        # The first completion logit is at the last prefill
                        # position. Capture subsequent ordinary decode only.
                        pos=ib.positions[inds]
                        prefill=self.sampler.req_states.prefill_len.gpu[mapping.long()]
                        x=hidden_states[inds]
                        z=x[pos>=prefill][:state['limit']-state['count']]
                        if z.numel():
                            if z.dtype!=torch.float16 or not bool(torch.isfinite(z).all()):
                                raise RuntimeError('capture requires finite FP16 decode hidden states')
                            state['parts'].append(z.cpu().contiguous());state['count']+=len(z)
            return old(self,hidden_states,input_batch,grammar_output)
        GPUModelRunner.sample=sample;_capture=state
        return dict(rank=rank,limit=state['limit'])

    def lighthead_capture_finish(self,out):
        global _capture
        import hashlib
        import torch
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
        if _capture is None:raise RuntimeError('capture was not installed')
        state=_capture;_capture=None;GPUModelRunner.sample=state['old']
        if state['count']!=state['limit']:
            raise RuntimeError(f"insufficient decode rows {state['count']}/{state['limit']}")
        z=torch.cat(state['parts'],dim=0).contiguous()
        path=Path(out)/f"rank{state['rank']}.pt"
        if path.exists():raise FileExistsError(path)
        torch.save(z,path)
        return dict(rank=state['rank'],rows=len(z),hidden=z.shape[1],dtype=str(z.dtype),
                    sha256=hashlib.sha256(z.numpy().tobytes()).hexdigest(),file=path.name)
