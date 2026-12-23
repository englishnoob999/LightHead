"""Finite-support stochastic target verification, with native vLLM rejection."""
import math
import os
from lighthead.sampling.policy import effective_parameters


def target_sampling_enabled(env=None):
    env=os.environ if env is None else env
    mode=env.get('LIGHTHEAD_SPEC_TARGET_SAMPLING','stochastic')
    if mode not in ('stochastic','greedy'):
        raise ValueError('LIGHTHEAD_SPEC_TARGET_SAMPLING must be stochastic or greedy')
    return mode=='stochastic'


def target_sampling_k(seed_count,env=None):
    env=os.environ if env is None else env
    k=int(env.get('LIGHTHEAD_SPEC_TARGET_TOP_K',str(min(20,seed_count))))
    if not 1<=k<=seed_count:
        raise ValueError('LIGHTHEAD_SPEC_TARGET_TOP_K must fit LIGHTHEAD_SEED_COUNT')
    return k


def stochastic_request_issue(runner,sampler,batch,max_k):
    """Only reviewed, rank-preserving operations may follow candidate screening.

    Temperature and finite top-k/p are intentional mask processors. Do not
    confuse these with arbitrary masking or bias, which can promote a pruned ID.
    """
    if not batch.num_draft_tokens:
        return 'no draft tokens (ordinary native sampler)'
    if getattr(runner.speculator,'draft_logits',None) is not None:
        return 'probabilistic draft logits'
    if getattr(runner,'masked_token_ids',None) is not None:
        return 'model token mask'
    try:
        st=sampler.sampling_states
        processors=sampler.logits_processors
        if [type(p).__name__ for p in processors]!=['LogitBiasState','PenaltiesState','BadWordsState']:
            return 'custom logits processors'
        bias,penalties,bad_words=processors
        for j in batch.idx_mapping_np:
            j=int(j)
            if (bias.use_logit_bias[j] or penalties.use_penalty[j] or bad_words.num_bad_words.np[j]
                or (sampler.thinking_budget_state.enabled and sampler.thinking_budget_state.use_thinking_budget[j])):
                return 'logit bias, penalties, bad words or thinking budget'
            if float(st.min_p.np[j])!=0.:
                return 'min-p'
            par=effective_parameters(st.top_k.np[j],st.top_p.np[j],st.temperature.np[j],max_k)
            if par is None or int(st.top_k.np[j])>max_k or float(st.temperature.np[j])<=0:
                return 'target needs positive temperature and finite top-k within configured bound'
            if not math.isfinite(float(st.temperature.np[j])):
                return 'non-finite temperature'
    except (AttributeError,IndexError,TypeError,ValueError):
        return 'sampler state contract'
    return None


def stochastic_verification_issue(runner,sampler,batch,grammar_output,rows,paths,dispatch,max_k):
    from .speculative import verification_issue
    return verification_issue(runner,sampler,batch,grammar_output,rows,paths,
        dispatch=dispatch,sampling_k=max_k)


def native_verify(runner,logits,batch,hidden=None,counts=None):
    # Do not replace the acceptance RNG, residual draw, or bookkeeping.
    reject=runner.rejection_sampler
    result=reject(logits,batch,runner.speculator.draft_logits)
    if os.getenv('LIGHTHEAD_SPEC_TARGET_SHADOW')=='1':
        import torch
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled
        stock=runner.model_state.compute_sample_logits(hidden)
        # Same verified hidden states, request parameters, positions and seeds.
        # Compare the *distributions* after the actual vLLM filter, as well as
        # the accept/reject, sampled token and correction bookkeeping.
        s=runner.sampler
        draft,pos=gather_draft_sampled(batch.input_ids,batch.positions,batch.logits_indices,
            batch.expanded_idx_mapping,batch.expanded_local_pos,s.req_states.prefill_len.gpu)
        args=(batch.expanded_idx_mapping,batch.idx_mapping,batch.idx_mapping_np,pos,
              draft,batch.expanded_local_pos,batch.seq_lens_cpu_upper_bound.numpy())
        f1=s.apply_sampling_params(logits,*args)
        f2=s.apply_sampling_params(stock,*args)
        same_distribution=torch.equal(f1,f2)
        reference=reject(stock,batch,runner.speculator.draft_logits)
        same_counts=all(torch.equal(getattr(result,k),getattr(reference,k)) for k in
            ('num_sampled','num_rejected'))
        live=torch.arange(reference.sampled_token_ids.shape[1],device=stock.device)[None,:]<reference.num_sampled[:,None]
        same_tokens=same_counts and torch.equal(result.sampled_token_ids[live],reference.sampled_token_ids[live])
        if counts is not None:
            key='spec_sampling_shadow_checked';counts[key]=counts.get(key,0)+1
            bad_key='spec_sampling_shadow_mismatch'
            counts[bad_key]=counts.get(bad_key,0)+int(not (same_distribution and same_tokens))
            if counts[key]==1 or counts[key]%128==0 or not (same_distribution and same_tokens):
                print(f'[LightHead] speculative target_sampling shadow checked={counts[key]} mismatch={counts[bad_key]} distribution={same_distribution} tokens={same_tokens}',flush=True)
        if not (same_distribution and same_tokens):
            result=reference
    return result,result.num_sampled,result.num_rejected
