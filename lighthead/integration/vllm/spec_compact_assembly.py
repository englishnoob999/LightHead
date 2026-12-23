"""Assemble the accepted prefix of independently verified logits rows."""
import torch
import triton as tr
import triton.language as tl


@tr.jit
def _assemble(Accept,Token,Draft,Offsets,Sampled,Counts,
              WIDTH:tl.constexpr,B:tl.constexpr):
    req=tl.program_id(0)
    start=tl.load(Offsets+req)
    end=tl.load(Offsets+req+1)
    j=tl.arange(0,B)
    row=start+j
    draft_row=row+1<end
    accepted=tl.load(Accept+row,draft_row,False)
    reject=draft_row&~accepted
    first=tl.min(tl.where(reject,j,WIDTH),0)
    count=tl.minimum(end-start,first+1)
    accepted_draft=tl.load(Draft+row,draft_row,-1)
    token=tl.load(Token+row,row<end,-1)
    chosen=tl.where(draft_row&accepted,accepted_draft,token)
    tl.store(Sampled+req*WIDTH+j,tl.where(j<count,chosen,-1),j<WIDTH)
    tl.store(Counts+req,count)


def assemble(path,batch,sampler,num_speculative_steps):
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    if batch.num_draft_tokens:
        width=num_speculative_steps+1
        sampled=torch.empty((batch.num_reqs,width),device=path.spec_token.device,dtype=torch.int64)
        counts=torch.empty_like(batch.seq_lens[:batch.num_reqs])
        _assemble[(batch.num_reqs,)](path.spec_accept,path.spec_token,path.spec_next_draft,
            batch.cu_num_logits,sampled,counts,width,tr.next_power_of_2(width),num_warps=1)
    else:
        sampled=path.spec_token[:batch.num_reqs,None].clone()
        counts=batch.seq_lens.new_ones(batch.num_reqs)
    num_sampled,num_rejected=get_num_sampled_and_rejected(counts,batch.seq_lens,
        batch.cu_num_logits,batch.idx_mapping,sampler.req_states.prefill_len.gpu)
    return SamplerOutput(sampled_token_ids=sampled,logprobs_tensors=None,num_nans=None,
        num_sampled=num_sampled,num_rejected=num_rejected,sampling_mask_tensors=None)
