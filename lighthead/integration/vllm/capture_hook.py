"""Stock eager capture, rank-private files, no modifications to the output.
TP2 stores actual gathered stock logits on rank 0, and the original rank inputs.
No candidate computation or collective is introduced into the stock capture.
"""
import functools,json,os
from pathlib import Path
_installed=False

def install():
    global _installed
    if _installed:return
    import torch
    from vllm.distributed import get_tensor_model_parallel_rank,get_tensor_model_parallel_world_size,get_pp_group
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from lighthead.data.checkpoint_tools.capture import digest
    from lighthead.utils.common import write
    root=Path(os.environ['LIGHTHEAD_CAPTURE_DIR']);conf=json.loads((root/'config.json').read_text())
    old=LogitsProcessor._apply_head;old_forward=LogitsProcessor.forward;meta=None;wave=None;calls=0;saved={};last_path=None
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    if hasattr(torch.backends.cuda.matmul,'allow_fp16_accumulation'):torch.backends.cuda.matmul.allow_fp16_accumulation=False
    @functools.wraps(old)
    @torch.inference_mode()
    def head(self,lm_head,hidden_states,embedding_bias=None):
        nonlocal meta,wave,calls,saved,last_path
        last_path=None
        arm=root/'armed.json'
        if not arm.exists():return old(self,lm_head,hidden_states,embedding_bias)
        req=json.loads(arm.read_text());rank=get_tensor_model_parallel_rank();tp=get_tensor_model_parallel_world_size();w=lm_head.weight;n=conf['vocab'];d=conf['hidden']
        if (tp!=conf['tp'] or get_pp_group().world_size!=1 or getattr(lm_head,'tp_size',None)!=tp or tuple(w.shape)!=(n//tp,d) or not w.is_contiguous() or w.dtype!=torch.float16 or hidden_states.ndim!=2 or hidden_states.shape[1]!=d or hidden_states.dtype!=torch.float16 or embedding_bias is not None or getattr(lm_head,'bias',None) is not None or not isinstance(lm_head.quant_method,(UnquantizedEmbeddingMethod,UnquantizedLinearMethod)) or getattr(self,'head_dtype',None) not in (None,torch.float16) or getattr(self,'soft_cap',None) is not None or getattr(self,'logits_as_input',False) or float(getattr(self,'scale',1.))!=1. or getattr(self,'org_vocab_size',None)!=n or torch.cuda.is_current_stream_capturing()):
            raise RuntimeError('model-family support capture requires neutral unpadded FP16 projection, TP/PP contract')
        folder=root/f'rank{rank}';folder.mkdir(exist_ok=True)
        if meta is None:
            meta=dict(n=w.shape[0],k=d,vocab=n//tp,sha256_fp16=digest(w),dtype=str(w.dtype),rank=rank,tp=tp,full_vocab=n,device=torch.cuda.get_device_name(w.device));write(folder/'head_meta.json',meta)
        if wave!=req['wave']:wave=req['wave'];calls=0;saved={}
        calls+=1;m=hidden_states.shape[0]
        take=m in req['shapes'] and saved.get(m,0)<req['limit']
        x=hidden_states.detach().contiguous().clone() if take else None
        out=old(self,lm_head,hidden_states,embedding_bias)
        if take:
            if not torch.equal(x,hidden_states) or not bool(torch.isfinite(x).all()):raise RuntimeError('input changed or nonfinite')
            if out is None and (rank==0 or tp==1):raise RuntimeError('rank0 stock logits missing')
            if out is not None and (out.dtype!=torch.float16 or tuple(out.shape) not in ((m,n),(m,n//tp)) or not bool(torch.isfinite(out).all())):raise RuntimeError('stock logits contract')
            # For TP1 enforce actual reference equality for every saved original batch.
            if tp==1:
                ref=torch.nn.functional.linear(x,w)
                if not torch.equal(ref.contiguous().view(torch.int16),out.contiguous().view(torch.int16)):raise RuntimeError('actual stock projection differs from F.linear')
            path=folder/f'wave{wave:04d}_call{calls:06d}.pt';tmp=path.with_suffix('.tmp')
            record=dict(hidden=x.cpu(),request_index=wave,m=m,call=calls,rank=rank)
            if tp==2 and out is not None:
                record['stock' if out.shape[1]==n else 'local']=out.detach().contiguous().cpu()
            torch.save(record,tmp);tmp.replace(path);saved[m]=saved.get(m,0)+1;last_path=path
        return out
    @functools.wraps(old_forward)
    def forward(self,*args,**kwargs):
        nonlocal last_path
        last_path=None
        result=old_forward(self,*args,**kwargs)
        path=last_path;last_path=None
        if conf['tp']==2 and path is not None and get_tensor_model_parallel_rank()==0 and isinstance(result,torch.Tensor):
            z=torch.load(path,map_location='cpu',weights_only=True)
            if tuple(result.shape)==(z['m'],conf['vocab']):
                if result.dtype!=torch.float16 or not bool(torch.isfinite(result).all()):raise RuntimeError('gathered stock logits invalid')
                actual=result.detach().contiguous().cpu()
                if 'stock' in z and not torch.equal(z['stock'].view(torch.int16),actual.view(torch.int16)):raise RuntimeError('stock logits transformed unexpectedly')
                z['stock']=actual;tmp=path.with_suffix('.tmp');torch.save(z,tmp);tmp.replace(path)
        return result
    LogitsProcessor._apply_head=head;LogitsProcessor.forward=forward;_installed=True
    print('[model-family support] stock eager capture hook',flush=True)
