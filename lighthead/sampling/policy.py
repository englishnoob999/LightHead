"""Sampling eligibility for serving and fixed reference evaluations."""
import struct,math,os

def f32(x):return struct.unpack('f',struct.pack('f',x))[0]

def effective_parameters(k,p,temp,max_k=None):
    """Actual finite top-k support needed by the certificate, not a request default.

    Greedy needs only the maximum, including ties. Unlimited stochastic
    sampling needs the full vocabulary and is not a sparse top-k certificate.
    The temperature interval keeps every nonzero binary16 value in the normal
    binary32 range after scaling; adjacent distinct half values are separated
    by much more than the FP32 division error. Extreme values use Stock.
    """
    try:
        t=f32(float(temp));p=f32(float(p));k=int(k)
        if t==0.:return (1,1.,0.)
        if not (math.isfinite(t) and 2.**-80<=t<=2.**80 and 0.<p<=1. and k>=1):return None
        if max_k is not None and k>max_k:return None
        return k,p,t
    except (TypeError,ValueError,OverflowError):return None

# Small batches are cheaper with scalar guards. Only an affirmative vector
# result may bypass the original per-request checks; rejected/unknown layouts
# retain the original decision and error reason. Never coerce CUDA tensors.
HOST_VECTOR_ENABLED=os.getenv('LIGHTHEAD_HOST_VECTOR_POLICY','1')!='0'
HOST_VECTOR_MIN_ROWS=24


def all_supported_numpy(s,idx,max_k,*,positive_only=False,temperature_range=None):
    if not HOST_VECTOR_ENABLED or len(idx)<HOST_VECTOR_MIN_ROWS:return False
    try:
        import numpy as np
        if type(idx) is not np.ndarray or idx.ndim!=1 or idx.dtype.kind not in 'iu':return False
        if idx.size==0 or idx.min()<0:return False
        last=int(idx.max())
        bias,penalties,bad_words=s.logits_processors
        st=s.sampling_states
        flags=[bias.use_logit_bias,penalties.use_penalty,bad_words.num_bad_words.np]
        if s.thinking_budget_state.enabled:flags.append(s.thinking_budget_state.use_thinking_budget)
        numeric=(st.top_k.np,st.top_p.np,st.temperature.np,st.min_p.np)
        # Exact ndarray, not a tensor, subclass, object array or conversion.
        # FP32 is the actual storage contract used by the scalar f32 guards.
        arrays=(*flags,*numeric)
        if any(type(a) is not np.ndarray or a.ndim!=1 or last>=len(a) for a in arrays):return False
        if any(a.dtype.kind not in 'biu' for a in flags):return False
        if numeric[0].dtype.kind not in 'iu' or any(a.dtype!=np.float32 for a in numeric[1:]):return False
        if any(a[idx].any() for a in flags):return False
        k,p,t,minimum=(a[idx] for a in numeric)
        if (minimum!=0.).any():return False
        valid=(t>=2.**-80)&(t<=2.**80)&(p>0.)&(p<=1.)&(k>=1)&(k<=max_k)
        if temperature_range is not None:
            valid&=(t>=temperature_range[0])&(t<=temperature_range[1])
        if not positive_only:valid|=(t==0.)
        return bool(valid.all())
    except (ImportError,AttributeError,IndexError,TypeError,ValueError,OverflowError):
        return False


def lower_cutoff(lower,k,max_k):
    """A kth lower endpoint is a certified lower bound on the true kth logit."""
    return lower.topk(max_k,dim=1,sorted=True).values.gather(1,(k.long()-1).clamp(0,max_k-1)[:,None]).flatten().float()

def safe(p,k,top_p,temp,dynamic=False,*,max_k=None,positive_temp_only=False,temperature_range=None):
    try:
        params=(effective_parameters(p.top_k,p.top_p,p.temperature,max_k) is not None if dynamic else p.top_k==k and f32(p.top_p)==f32(top_p) and f32(p.temperature)==f32(temp) and p.seed is not None)
        if positive_temp_only and f32(p.temperature)<=0.:return False
        if temperature_range is not None:
            t=f32(p.temperature)
            if t!=0. and not temperature_range[0]<=t<=temperature_range[1]:return False
        if not(params and p.min_p==0 and p.repetition_penalty==1 and p.frequency_penalty==0 and p.presence_penalty==0 and p.min_tokens==0 and p.logprobs is None and p.prompt_logprobs is None and p.n==1):return False
        return all(getattr(p,x,None) in (None,[],{},()) for x in ('logit_bias','allowed_token_ids','bad_words','bad_words_token_ids','structured_outputs','guided_decoding','logits_processors','extra_args','logprob_token_ids','thinking_token_budget'))
    except (AttributeError,TypeError,ValueError,OverflowError):return False

MIXED_SCHEDULE=-1  # resolve M from InputBatch.logits_indices, not scheduled token count


class Policy:
    def __init__(self,k,p,temp,dynamic=False,allow_mixed=False,*,max_k=None,positive_temp_only=False,allow_speculative=False,temperature_range=None):
        self.k=k;self.p=p;self.temp=temp;self.dynamic=dynamic;self.allow_mixed=allow_mixed;self.requests={}
        self.max_k=max_k;self.positive_temp_only=positive_temp_only;self.allow_speculative=allow_speculative;self.temperature_range=temperature_range
    def update(self,s):
        for rid in getattr(s,'finished_req_ids',()) or ():self.requests.pop(rid,None)
        new=getattr(s,'scheduled_new_reqs',None);cached=getattr(s,'scheduled_cached_reqs',None);counts=getattr(s,'num_scheduled_tokens',None);drafts=getattr(s,'scheduled_spec_decode_tokens',None)
        if new is None or cached is None or counts is None or drafts is None:return 0
        for r in new:
            tokens=getattr(r,'prompt_token_ids',None);self.requests[r.req_id]=(len(tokens) if tokens is not None else None,safe(getattr(r,'sampling_params',None),self.k,self.p,self.temp,self.dynamic,max_k=self.max_k,positive_temp_only=self.positive_temp_only,temperature_range=self.temperature_range))
        m=len(counts)
        if (drafts and not self.allow_speculative) or not 1<=m<=64:return 0
        ids=getattr(cached,'req_ids',None);computed=getattr(cached,'num_computed_tokens',None);produced=getattr(cached,'num_output_tokens',None)
        if not drafts and not new and not any(x is None or len(x)!=m for x in (ids,computed,produced)) and set(ids)==set(counts):
            if all(allowed and prompt is not None and counts[rid]==1 and c>=prompt and (o>=0 if self.dynamic else o>0)
                   for rid,c,o in zip(ids,computed,produced)
                   for prompt,allowed in [self.requests.get(rid,(None,False))]):
                return m
        if not self.allow_mixed:return 0
        # In a mixed step the request count and transformer token count are
        # not the LM-head geometry. Defer shape selection until sample().
        # Every scheduled request must have passed the original sampling
        # policy, including prompt-logprob and logits-processor restrictions.
        if ids is None or computed is None or produced is None or len(ids)!=len(computed) or len(ids)!=len(produced):return 0
        scheduled=[r.req_id for r in new]+list(ids)
        if drafts and (not self.allow_speculative or not set(drafts).issubset(counts)):return 0
        if len(scheduled)!=m or set(scheduled)!=set(counts):return 0
        if any(not isinstance(count,int) or count<1 for count in counts.values()):return 0
        if not all(prompt is not None and allowed for rid in scheduled
                   for prompt,allowed in [self.requests.get(rid,(None,False))]):return 0
        return MIXED_SCHEDULE

def serving_rows(batch):
    # The runner gathers this many hidden states for the LM head. Scheduled
    # prefill token counts are transformer rows, not sampling rows.
    return batch.logits_indices.numel()


def fixed_mixed_prefill_enabled(cfg):
    """One fixed-request mixed-schedule gate for both TP1 and TP2.

    Dynamic serving already uses the sampler's actual rows; strict/audit and
    speculative paths must not opt into the ordinary mixed policy.
    """
    return bool(cfg.get('mode')=='speed' and cfg.get('execution_mode','strict')=='performance'
                and cfg.get('mixed_prefill',True) and not cfg.get('dev_full_audit')
                and not cfg.get('serving_dynamic'))


def resolve_sampling_rows(scheduled_m,batch,*,dynamic=False):
    """Translate a policy sentinel to the actual LM-head M, not prefill length."""
    mixed=scheduled_m==MIXED_SCHEDULE
    return (serving_rows(batch) if dynamic or mixed else scheduled_m),mixed


def allowed(s,ib,grammar,runner,opt,sampler_type,m,max_k=None):
    dynamic=max_k is not None
    try:
        if (type(s) is not sampler_type or grammar is not None or ib.num_reqs!=m or ib.num_draft_tokens!=0 or len(ib.idx_mapping_np)!=m or (not dynamic and getattr(runner,'batch_sharder',None) is not None) or s.compute_nans or s.return_sampling_mask or s.trace_replay_state is not None or (s.use_flashinfer and not dynamic) or s.use_xpu_sampler):return False
        if [type(t).__name__ for t in s.logits_processors]!=['LogitBiasState','PenaltiesState','BadWordsState']:return False
        bias, penalties, bad_words = s.logits_processors
        idx=ib.idx_mapping_np;st=s.sampling_states
        if len(set(int(i) for i in idx))!=m or s.get_logprobs_dims(idx) is not None:return False
        bf16=str(getattr(getattr(runner,'model_config',None),'dtype',None))=='torch.bfloat16'
        if dynamic and all_supported_numpy(s,idx,max_k,temperature_range=(2.**-20,2.**20) if bf16 else None):return True
        for i in idx:
            i=int(i)
            if i<0 or (s.thinking_budget_state.enabled and bool(s.thinking_budget_state.use_thinking_budget[i])):return False
            if float(st.min_p.np[i])!=0.:return False
            if dynamic:
                # Match the enabled processors on the actual request slots.
                # Prompt logprobs use their own projection in vLLM.
                if bias.use_logit_bias[i] or penalties.use_penalty[i] or bad_words.num_bad_words.np[i]:
                    return False
                if effective_parameters(st.top_k.np[i],st.top_p.np[i],st.temperature.np[i],max_k) is None:return False
                if bf16:
                    t=float(st.temperature.np[i])
                    if t!=0. and not 2.**-20<=t<=2.**20:return False
            elif not(int(st.top_k.np[i])==opt['k'] and f32(st.top_p.np[i])==f32(opt['p']) and f32(st.temperature.np[i])==f32(opt['temperature']) and bool(st.seeds_set[i])):return False
        return True
    except (AttributeError,IndexError,TypeError,ValueError,OverflowError):return False
