"""Diagnostic-only trace. Synchronizes GPU; never use its times as benchmarks."""
import functools,hashlib,json,os
from pathlib import Path

_installed=False

def install():
    global _installed
    if _installed:return
    import torch
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from lighthead.integration.bootstrap import plugin
    from vllm.v1.worker.gpu.sample import sampler as mod
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    native_sample=mod.Sampler.sample
    old=GPUModelRunner.sample
    path=Path(os.environ['LIGHTHEAD_TRACE_FILE'])
    step=0
    def write(rec):
        with path.open('a',encoding='utf-8') as f:f.write(json.dumps(rec,separators=(',',':'))+'\n')
    @functools.wraps(old)
    @torch.inference_mode()
    def sample(self,hidden_states,input_batch,grammar_output):
        nonlocal step
        if torch.cuda.is_current_stream_capturing():return old(self,hidden_states,input_batch,grammar_output)
        ib=input_batch;step+=1
        before=sum(v for k,v in plugin.COUNTS.items() if k.startswith('lighthead_runtime_m') and k.endswith('_attempted'))
        try:
            inds=ib.logits_indices;mapping=ib.expanded_idx_mapping;m=inds.numel()
            if m!=ib.num_reqs or mapping.numel()!=m or ib.num_draft_tokens!=0 or hidden_states.ndim!=2:raise ValueError('not one logits row per request')
            # Use the actual indexed rows and RNG arguments from the live validation adapter.
            x=hidden_states[inds].contiguous();raw=x.view(torch.uint8).cpu().numpy()
            seed=self.sampler.sampling_states.seeds.gpu[mapping].cpu().tolist()
            pos=ib.positions[inds].cpu().tolist();inp=ib.input_ids[inds].cpu().tolist()
            rows=[dict(seed=int(seed[i]),pos=int(pos[i]),input=int(inp[i]),hidden=hashlib.sha256(raw[i].tobytes()).hexdigest()) for i in range(m)]
            rec=dict(step=step,m=m,hidden_shape=list(hidden_states.shape),hidden_dtype=str(x.dtype),rows=rows)
            # Preserve the exact inputs before the optimized path runs.
            shadow_x=x.clone()
        except (AttributeError,IndexError,TypeError,ValueError,RuntimeError) as e:
            rec=dict(step=step,unsupported=str(e))
        try:
            result=old(self,hidden_states,ib,grammar_output)
        except BaseException as e:
            rec['runner_error']=repr(e);write(rec);raise
        after=sum(v for k,v in plugin.COUNTS.items() if k.startswith('lighthead_runtime_m') and k.endswith('_attempted'))
        rec['optimized_attempt']=after-before
        if 'rows' in rec:
            try:
                out,ns,nr=result;ids=out.sampled_token_ids.reshape(-1).cpu().tolist()
                if len(ids)!=len(rec['rows']):raise ValueError('sample output shape differs')
                for r,i in zip(rec['rows'],ids):r['token']=int(i)
                rec['num_sampled']=ns.reshape(-1).cpu().tolist();rec['num_rejected']=nr.reshape(-1).cpu().tolist()
                if len(rec['num_sampled'])!=len(ids) or len(rec['num_rejected'])!=len(ids):raise ValueError('accounting shape differs')
                for r,ns_i,nr_i in zip(rec['rows'],rec['num_sampled'],rec['num_rejected']):r['sampled']=int(ns_i);r['rejected']=int(nr_i)
                if rec['optimized_attempt']:
                    # Same call signature as live validation's independent live audit.
                    # This is an additional diagnostic native call, not a speed measurement.
                    ref_logits=self.model_state.compute_sample_logits(shadow_x)
                    rt,rf=native_sample(self.sampler,ref_logits.clone(),ib.expanded_idx_mapping,ib.idx_mapping,ib.idx_mapping_np,ib.positions[inds],ib.input_ids[inds],ib.expanded_local_pos,ib.seq_lens_cpu_upper_bound.numpy(),return_logprobs=False)
                    ref_ids=rt.reshape(-1).cpu().tolist()
                    if len(ref_ids)!=len(ids):raise ValueError('shadow output shape differs')
                    rec['shadow_checked']=True
                    rec['shadow_bad']=sum(int(a)!=int(b) for a,b in zip(ids,ref_ids))
                    rns,rnr=get_num_sampled_and_rejected(ib.seq_lens.new_ones(ib.num_reqs),ib.seq_lens,ib.cu_num_logits,ib.idx_mapping,self.sampler.req_states.prefill_len.gpu)
                    rec['accounting_bad']=int(not torch.equal(ns,rns))+int(not torch.equal(nr,rnr))
                    if rec['shadow_bad'] or rec['accounting_bad']:
                        torch.save(dict(hidden=shadow_x.cpu(),native_logits=ref_logits.cpu(),native_filtered=rf.cpu(),actual_token=out.sampled_token_ids.cpu(),native_token=rt.cpu(),seed=seed,pos=pos,input=inp),path.parent/'shadow_mismatch.pt')
                    for r,t in zip(rec['rows'],ref_ids):r['native_token']=int(t)
                else:
                    rec['shadow_checked']=False
                    rec['shadow_bad']=0
                    for r in rec['rows']:r['native_token']=r['token']

            except (AttributeError,IndexError,TypeError,ValueError,RuntimeError) as e:rec['unsupported']=str(e)
        write(rec)
        if rec.get('optimized_attempt') and ('unsupported' in rec or not rec.get('shadow_checked') or rec.get('shadow_bad') or rec.get('accounting_bad')):
            # Fail closed, but keep the failing trace record for diagnosis.
            raise RuntimeError(f'same-state trace same-state native comparison failed at step {step}: {rec.get("unsupported", rec.get("shadow_bad"))}')
        return result
    GPUModelRunner.sample=sample;_installed=True
    print('[126 trace] diagnostic synchronization enabled:',path,flush=True)
