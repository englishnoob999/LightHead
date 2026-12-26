"""Finite-support stochastic target verification, with native vLLM rejection."""
import math
import os
from typing import NamedTuple
from lighthead.sampling.policy import effective_parameters


class CompactTargetOutput(NamedTuple):
    path: object
    rows: int


def compact_enabled(runner):
    if os.getenv('LIGHTHEAD_SPEC_COMPACT','1')=='0':return False
    rs=runner.rejection_sampler
    # Standard one-hot acceptance only. These optional upstream features
    # change the rejection algorithm and must continue to use native.
    if (getattr(rs,'use_block_verification',False) or getattr(rs,'fly_window_size',0)
            or getattr(rs,'synthetic_conditional_rates',None) is not None):
        return False
    try:
        import inspect
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample
        from .compact_verifier import compact_verify
        inspect.signature(rejection_sample).bind(*([None]*11),use_fp64=False)
    except (ImportError,AttributeError,TypeError,ValueError):
        return False
    return True


def get_compact_metadata(runner,batch):
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled
    sampler=runner.sampler
    draft,pos=gather_draft_sampled(batch.input_ids,batch.positions,batch.logits_indices,
        batch.expanded_idx_mapping,batch.expanded_local_pos,sampler.req_states.prefill_len.gpu)
    return draft,pos,batch.expanded_local_pos,sampler.sampling_states.seeds.gpu


def compact_result(runner,batch,output):
    from .spec_compact_assembly import assemble
    return assemble(output.path,batch,runner.sampler,runner.rejection_sampler.num_speculative_steps)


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


def stochastic_request_issue(runner,sampler,batch,max_k,*,allow_no_draft=False,bounded_temperature=False):
    """Only reviewed, rank-preserving operations may follow candidate screening.

    Temperature and finite top-k/p are intentional mask processors. Do not
    confuse these with arbitrary masking or bias, which can promote a pruned ID.
    """
    if not batch.num_draft_tokens and not allow_no_draft:
        return 'no draft tokens (ordinary native sampler)'
    if batch.num_draft_tokens and getattr(runner.speculator,'draft_logits',None) is not None:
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
            if bounded_temperature and not 2.**-20<=float(st.temperature.np[j])<=2.**20:
                return 'BF16 temperature outside certified domain'
    except (AttributeError,IndexError,TypeError,ValueError):
        return 'sampler state contract'
    return None


def stochastic_verification_issue(runner,sampler,batch,grammar_output,rows,paths,dispatch,max_k):
    from .speculative import verification_issue
    return verification_issue(runner,sampler,batch,grammar_output,rows,paths,
        dispatch=dispatch,sampling_k=max_k)


def distribution_mismatch_details(actual, reference, *, raw_actual=None, raw_reference=None,
                                  compact_path=None, batch=None, sampler=None):
    """Shadow-only evidence. Raw snapshots precede any in-place sampler operations."""
    import torch
    different=actual!=reference
    rows=different.any(dim=1).nonzero().flatten()
    details=dict(shape=list(actual.shape),actual_dtype=str(actual.dtype),
                 reference_dtype=str(reference.dtype),different_rows=int(rows.numel()),
                 different_values=int(different.sum().item()),raw_snapshot=raw_reference is not None,
                 examples=[])
    for row in rows[:4].tolist():
        af,rf=actual[row],reference[row]
        ids=different[row].nonzero().flatten()
        active_a,active_r=torch.isfinite(af),torch.isfinite(rf)
        entry=dict(row=row,actual_support=int(active_a.sum().item()),
                   stock_support=int(active_r.sum().item()),
                   only_actual=int((active_a&~active_r).sum().item()),
                   only_stock=int((active_r&~active_a).sum().item()),
                   finite_value_differences=int((different[row]&active_a&active_r).sum().item()))
        if compact_path is not None:
            entry["compact_done"]=bool(compact_path.spec_done[row].item())
        if batch is not None and sampler is not None:
            j=int(batch.expanded_idx_mapping[row].item())
            state=sampler.sampling_states
            k=int(state.top_k.np[j]);entry.update(k=k,p=float(state.top_p.np[j]),
                                                  temperature=float(state.temperature.np[j]),
                                                  local_position=int(batch.expanded_local_pos[row].item()))
            if raw_reference is not None and 0<k<=raw_reference.shape[1]:
                kth=torch.topk(raw_reference[row],k).values[-1]
                entry.update(stock_raw_kth=float(kth.item()),
                             stock_raw_kth_ties=int((raw_reference[row]==kth).sum().item()))
        ids=ids[:16]
        entry.update(ids=ids.tolist(),actual_filtered=af[ids].tolist(),stock_filtered=rf[ids].tolist())
        if raw_reference is not None:entry["stock_raw"]=raw_reference[row,ids].tolist()
        if raw_actual is not None:entry["actual_raw"]=raw_actual[row,ids].tolist()
        details["examples"].append(entry)
    return details


def native_verify(runner,logits,batch,hidden=None,counts=None,*,shadow_agree=None,result_override=None,filtered_override=None,profile_probe=None):
    # Compact one-hot verifier reuses native RNG; legacy paths call native directly.
    reject=runner.rejection_sampler
    compact=isinstance(logits,CompactTargetOutput)
    result=(result_override if result_override is not None else
            compact_result(runner,batch,logits) if compact else reject(logits,batch,runner.speculator.draft_logits))
    if os.getenv('LIGHTHEAD_SPEC_TARGET_SHADOW')=='1':
        compact_output=logits if compact else None
        if compact:
            from lighthead.native.lt_backend.spec_compact_path import materialize,materialize_filtered
            logits=materialize(logits.path)[:logits.rows]
        import torch
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled
        if profile_probe:profile_probe.mark('stock_head_start')
        stock=runner.model_state.compute_sample_logits(hidden)
        if profile_probe:
            profile_probe.mark('stock_head_end')
            # Preserve independent distribution comparison; time rejection on
            # a pristine copy, excluding the clone itself from the span.
            stock_for_reject=stock.clone()
            profile_probe.mark('stock_reject_start')
            reference=reject(stock_for_reject,batch,runner.speculator.draft_logits if batch.num_draft_tokens else None)
            profile_probe.mark('stock_reject_end')
        # Same verified hidden states, request parameters, positions and seeds.
        # Compare the *distributions* after the actual vLLM filter, as well as
        # the accept/reject, sampled token and correction bookkeeping.
        s=runner.sampler
        draft,pos=gather_draft_sampled(batch.input_ids,batch.positions,batch.logits_indices,
            batch.expanded_idx_mapping,batch.expanded_local_pos,s.req_states.prefill_len.gpu)
        args=(batch.expanded_idx_mapping,batch.idx_mapping,batch.idx_mapping_np,pos,
              draft,batch.expanded_local_pos,batch.seq_lens_cpu_upper_bound.numpy())
        # Small-M shadow only: preserve exact raw values before the native
        # sampler can mutate its input. Avoid extra full-vocab snapshots at
        # large M and never allocate them in timed serving.
        raw_actual=logits.clone() if stock.shape[0]<=8 and not profile_probe else None
        raw_reference=stock.clone() if raw_actual is not None else None
        f1=s.apply_sampling_params(logits,*args)
        if filtered_override is not None:f1=filtered_override(f1)
        f2=s.apply_sampling_params(stock,*args)
        if compact:f1=materialize_filtered(compact_output.path,f1.float())
        same_distribution=torch.equal(f1,f2)
        if not same_distribution:
            try:
                details=distribution_mismatch_details(f1,f2,raw_actual=raw_actual,raw_reference=raw_reference,
                    compact_path=compact_output.path if compact else None,batch=batch,sampler=s)
                print(f'[LightHead] speculative distribution mismatch: {details}',flush=True)
            except (RuntimeError,ValueError,AttributeError,IndexError,TypeError) as exc:
                print(f'[LightHead] speculative distribution mismatch diagnostic unavailable: {exc}',flush=True)
        if not profile_probe:
            reference=reject(stock,batch,runner.speculator.draft_logits if batch.num_draft_tokens else None)
        same_counts=all(torch.equal(getattr(result,k),getattr(reference,k)) for k in
            ('num_sampled','num_rejected'))
        width=min(result.sampled_token_ids.shape[1],reference.sampled_token_ids.shape[1])
        live=torch.arange(width,device=stock.device)[None,:]<reference.num_sampled[:,None]
        same_tokens=(same_counts and bool((reference.num_sampled<=width).all().item())
                     and torch.equal(result.sampled_token_ids[:,:width][live],reference.sampled_token_ids[:,:width][live]))
        matched=same_distribution and same_tokens
        if shadow_agree is not None:
            # This argument is supplied only by the TP2 serving route.
            matched=shadow_agree(matched,stock.device)==2
        if counts is not None:
            key='spec_sampling_shadow_checked';counts[key]=counts.get(key,0)+1
            row_key='spec_sampling_shadow_rows';counts[row_key]=counts.get(row_key,0)+stock.shape[0]
            draft_rows=int(batch.num_draft_tokens)
            dkey='spec_sampling_shadow_draft_rows';counts[dkey]=counts.get(dkey,0)+draft_rows
            skey='spec_sampling_shadow_draft_steps';counts[skey]=counts.get(skey,0)+int(draft_rows>0)
            bad_key='spec_sampling_shadow_mismatch'
            counts[bad_key]=counts.get(bad_key,0)+int(not matched)
            if shadow_agree is not None or counts[key]==1 or counts[key]%128==0 or (draft_rows>0 and counts[skey]==1) or not matched:
                extra=(f' compact_rows={counts.get("spec_sampling_compact_rows",0)} sampler_rescue_rows={counts.get("spec_sampling_sampler_rescue_rows",0)} native_packet_rows={counts.get("spec_sampling_native_rows",0)}' if shadow_agree is not None else '')
                print(f'[LightHead] speculative target_sampling shadow checked={counts[key]} mismatch={counts[bad_key]} rows={counts[row_key]} distribution={same_distribution} tokens={same_tokens} consensus={matched} draft_rows={counts[dkey]} draft_steps={counts[skey]}'+extra,flush=True)
        if profile_probe:profile_probe.finish()
        if not matched:
            result=reference
    return result,result.num_sampled,result.num_rejected
