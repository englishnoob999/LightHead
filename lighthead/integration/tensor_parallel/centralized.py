"""TP2: distributed INT5 projection, rank-zero-only certified refinement.
The original local FP16 GEMM geometry is retained for each shard on rank zero.
No collective is captured inside a conditional CUDA graph.
"""
from pathlib import Path
import torch
import hashlib
import json
import torch.nn.functional as F
from lighthead.utils.common import sha
from lighthead.data.checkpoint_tools.capture import digest
from lighthead.integration.vllm.shard import build_shard_head
from lighthead.native.lt_backend.native import qualify,restore,capture
from lighthead.native.lt_backend.gate import geometry as capacity_grid,validated_caps
from lighthead.native.qualification_tools.dispatch import bits_bad
from lighthead.bounds.directed.audit import audit_list
from lighthead.core.compact.graph import qualify_temperature
from .contract import choose_cap,centralized_fallback
from .plan import shared_capacity
from .path import LocalPath
from .sampler import DeferredSampler
from .packet import decode


class Projection:
    """Only the rank-local Humming Native INT5 GEMM in this graph."""
    def __init__(self,head,x):
        self.x=x.clone()
        self.graph,self.y=capture(lambda:head.approximate(self.x),x.device)
    def run(self,x):
        self.x.copy_(x);self.graph.replay();return self.y


def payload_digest(head):
    """Same transformed INT5 parameters and permutation, without FP16 conversion."""
    from lighthead.tuning.runtime import meta
    layer=head.layers[0];h=hashlib.sha256()
    h.update(meta(layer).to_str().encode())
    for name,t in sorted(list(layer.named_parameters())+[('channel_permutation',head.perm)]):
        h.update(json.dumps([name,list(t.shape),str(t.dtype)]).encode())
        for chunk in t.detach().contiguous().view(torch.uint8).flatten().split(16*1024*1024):
            h.update(chunk.cpu().numpy().tobytes())
    return h.hexdigest()


def build(state,cfg,w,asset,manifest,assets,lib,stock,evidence,fp64,group):
    rank=state['rank'];mode=cfg['mode'];opt=cfg['sampler'];ms=cfg['batch_sizes'];s,d=w.shape;n=2*s
    def make(weight,a):
        h,pad=build_shard_head(weight,a,cfg['variant'],ctas=cfg['ctas'],warps=cfg['warps'],pipeline=cfg['pipeline'],seed_backend=cfg['seed_backend']);h.sample_k=opt['k'];return h,pad
    local,padded=make(w,asset)
    local_payload=payload_digest(local);remote_payload=None
    projections={m:Projection(local,torch.zeros((m,d),device=w.device,dtype=w.dtype)) for m in ms}
    # Keep actual local FP16 weight in the model. On rank 1 the only retained
    # LightHead data are the projection layer, channel permutation and graphs.
    heads=[local] if rank==0 else []
    if rank==1:
        projection_owner=(local.layers[0],local.perm)
    else:
        projection_owner=local
        from lighthead.data.weights.prepare import load_model
        full,_=load_model(Path(cfg['bench']['model']),'cpu')
        other=full[s:2*s].contiguous()
        entry=manifest['assets']['1'];f=assets/entry['file']
        if tuple(full.shape)!=(n,d) or digest(other)!=entry['weight'] or sha(f)!=entry['sha256']:
            raise RuntimeError('rank-zero remote checkpoint/asset mismatch')
        remote_asset=torch.load(f,map_location='cpu',weights_only=True)
        if not remote_asset.get('data_free') or any(remote_asset['meta'].get(k)!=v for k,v in dict(n=s,k=d,vocab=s,sha256_fp16=entry['weight']).items()):raise RuntimeError('remote asset metadata mismatch')
        remote=other.to(w.device);del full,other
        other_head,_=make(remote,remote_asset);del remote_asset
        # The remote approximate layer is never used on rank zero at runtime.
        remote_payload=payload_digest(other_head)
        other_head.layers=[]
        heads.append(other_head)
    # Independent offline quantization on the two GPUs must produce the exact
    # same transformed INT5 payload for the remote shard; otherwise its
    # error certificate is not applicable. Compare before any fast execution.
    import torch.distributed as dist
    payload=torch.tensor(list(bytes.fromhex(local_payload)),device=w.device,dtype=torch.uint8)
    dist.broadcast(payload,src=dist.get_global_rank(group,1),group=group)
    mismatch=rank==0 and bytes(payload.cpu().tolist()).hex()!=remote_payload
    flag=torch.tensor([int(mismatch)],device=w.device,dtype=torch.int32)
    dist.all_reduce(flag,group=group)
    if int(flag.item()):raise RuntimeError('rank1 INT5 payload differs from rank0 certificate payload')
    payloads={'0':local_payload,'1':remote_payload} if rank==0 else {'1':local_payload}
    if evidence is not None and any(evidence[str(m)].get('projection_payloads')!=payloads for m in ms):
        raise RuntimeError('INT5 payload differs from validated cache')
    grid=capacity_grid(s,opt['k'],cfg['seed_count'],max(ms),limit=2048)
    cap=shared_capacity(grid,cfg['capacity']);paths={};samplers={};shapes={}
    for m in ms:
        x=torch.zeros((m,d),device=w.device,dtype=w.dtype)
        paths[m]=[];qualifications={};seed_caps={}
        if rank==0:
            for j,h in enumerate(heads):
                ref=stock if j==0 else lambda x,h=h:F.linear(x,h.w)
                if mode=='audit':
                    b,q=qualify(lib,h.w,m,grid,cfg['seed_count'],cfg['probes'],ref,cfg['workspace_mib']*1024**2,cfg['full_algos'])
                    caps=validated_caps(q,m,grid,cfg['seed_count'],'all');seed,c=choose_cap(caps,m,cfg['seed_count'],cap)
                else:
                    q=evidence[str(m)]['qualifications'][str(j)];caps=validated_caps(q,m,grid,cfg['seed_count'],'all');seed,c=choose_cap(caps,m,cfg['seed_count'],cap)
                    if evidence[str(m)]['seed_caps'][str(j)]!=seed or evidence[str(m)]['cap']!=cap:raise RuntimeError('centralized cached capacity mismatch')
                    b,_=restore(lib,h.w,m,sorted({seed,c}),q,cfg['seed_count'],cfg['probes'],ref,cfg['workspace_mib']*1024**2,cfg['full_algos'])
                if c!=cap:raise RuntimeError('both shard references need the requested common capacity')
                for test in (x,torch.randn_like(x)*.125):
                    if bits_bad(ref(test),F.linear(test,h.w)):raise RuntimeError('rank-zero native reference mismatch')
                h.bind_native(b)
                path=LocalPath(h,x,sorted({seed,c}),c,cfg['seed_count'],ref,cfg['policy'],rank=j,external_projection=True)
                path.force.fill_(True)
                try:
                    packet=path.run_projected(x,torch.zeros((m,s),device=w.device,dtype=w.dtype))
                    if int(path.route.item())!=0 or bool((packet[:,0]!=0).any()):raise RuntimeError('forced centralized fallback failed')
                finally:path.force.zero_()
                path.stats.zero_();paths[m].append(path);qualifications[str(j)]=q;seed_caps[str(j)]=seed
            sampler=DeferredSampler(m,n,cap,w.device,opt['k'],opt['p'],opt['temperature'],fp64)
            sampler.run(torch.cat([p.y for p in paths[m]],dim=1),sampler.seeds,sampler.pos)
            if int(sampler.route.item())!=3:raise RuntimeError('forced centralized sampler fallback failed')
            samplers[m]=sampler
        shapes[str(m)]=dict(cap=cap,projection_payloads=payloads,qualifications=qualifications,seed_caps=seed_caps,audited=0,sparse=0,global_fast=0,global_fallback=0,sparse_global_fast=0,both_sparse_global_fast=0,compact_certified=0,candidate_native=0,union_sum=0,union_max=0)
    temp_cases=qualify_temperature(opt['temperature'],n,w.device) if rank==0 else 0
    state.update(paths=paths,projections=projections,projection_owner=projection_owner,samplers=samplers,shapes=shapes,stock=stock,heads=heads,lib=lib,n=n,s=s,cap=cap)
    state['meta'].update(ready=True,strategy='rank0_refinement',local_n=s,padded_n=padded,temperature_cases=temp_cases,caps={str(m):cap for m in ms},approximate_gather_bytes={str(m):2*m*n for m in ms},refinement_device=0,local_refinement=rank==0,projection_payloads=payloads)


def audit_shards(paths,gathered,ref,opt,cap,n):
    keys,values,good=decode(gathered,n,cap);valid=(keys>=0)&(keys<n);idx=keys.long().clamp(0,n-1);m=ref.shape[0];s=n//2
    rows=torch.arange(m,device=ref.device)[:,None].expand_as(keys)
    merged=torch.full_like(ref,-torch.inf);merged[rows[valid],idx[valid]]=values[valid]
    result={};glob_k=ref.topk(opt['k'],dim=1).values[:,-1:]
    result['global_missing']=int(((ref>=glob_k)&~torch.isfinite(merged)).sum().item()) if bool(good.item()) else 0
    result['global_retained']=bits_bad(values[valid].contiguous(),ref.gather(1,idx)[valid].contiguous())
    for j,p in enumerate(paths):
        st=p.state;local_ref=ref[:,j*s:(j+1)*s].contiguous();rf=local_ref.float();kth=local_ref.topk(opt['k'],dim=1).values[:,-1:];seed=local_ref.gather(1,st['seed']);sparse=int(p.route.item())==1
        lk=keys[:,j*cap:(j+1)*cap];lv=values[:,j*cap:(j+1)*cap];valid_local=(lk>=j*s)&(lk<(j+1)*s);li=(lk.long()-j*s).clamp(0,s-1)
        mask=torch.zeros_like(st['mask']);mask[rows[:,:cap][valid_local],li[valid_local]]=True
        bad=dict(bounds=int(((rf<st['lower'])|(rf>st['upper'])|~torch.isfinite(st['lower'])|~torch.isfinite(st['upper'])).sum().item()),missing=int(((local_ref>=kth)&~mask).sum().item()) if sparse else 0,head=bits_bad(lv[valid_local].contiguous(),local_ref.gather(1,li)[valid_local].contiguous()),mask=int((mask!=st['mask']).sum().item()) if sparse else int(valid_local.sum().item()),duplicates=int(valid_local.sum().item()-mask.sum().item()),seed=bits_bad(st['seed_values'].half().contiguous(),seed.contiguous()),seed_bounds=int(((seed.float()<st['seed_lower'])|(seed.float()>st['seed_upper'])|~torch.isfinite(st['seed_lower'])|~torch.isfinite(st['seed_upper'])).sum().item()),threshold=int(((st['threshold']>kth.flatten().float())|~torch.isfinite(st['threshold'])).sum().item()),list=audit_list(st),route=int(int(p.route.item()) not in (0,1) or (sparse and int(p.bad.item())!=0)))
        result.update({f'shard{j}_{k}':v for k,v in bad.items()})
    return result


def run(state,cfg,self,hidden_states,ib,grammar,m,old_runner,old_sample,allowed,sampler_type,group,all_gather,save,agree):
    import torch.distributed as dist
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    h=hidden_states;s=self.sampler;rank=state['rank'];mode=cfg['mode'];opt=cfg['sampler'];cap=state['cap'];n=state['n'];p=state['projections'].get(m)
    inds=ib.logits_indices;mapping=ib.expanded_idx_mapping;seeds=s.sampling_states.seeds.gpu;positions=ib.positions
    eligible=(p is not None and allowed(s,ib,grammar,self,opt,sampler_type,m) and h.ndim==2 and h.shape[-1]==p.x.shape[-1] and h.dtype==p.x.dtype and h.device==p.x.device and inds.numel()==m and mapping.numel()==m and h.is_contiguous() and all(z.ndim==1 and z.is_contiguous() and z.device==h.device and z.dtype in (torch.int32,torch.int64) for z in (inds,mapping,seeds,positions)))
    elig=torch.tensor([int(eligible),m if eligible else 0],device=h.device,dtype=torch.int32);dist.all_reduce(elig,group=group);votes,msum=elig.tolist()
    if votes!=2:
        state['counts']['bypass']+=1;return old_runner(self,h,ib,grammar)
    if msum!=2*m:raise RuntimeError('centralized TP2 M mismatch')
    x=h[inds].contiguous();approx=all_gather(p.run(x),dim=-1)
    if approx.shape!=(m,n) or approx.dtype!=torch.float16:raise RuntimeError('distributed INT5 projection contract')
    packet=None;sampler=None
    # Broadcast one decision + M tokens; rank 1 does no refinement or sampling.
    control=torch.empty(m+2,device=h.device,dtype=torch.int64)
    if rank==0:
        paths=state['paths'][m];packet=torch.cat([path.run_projected(x,approx[:,j*state['s']:(j+1)*state['s']]) for j,path in enumerate(paths)],dim=1)
        sampler=state['samplers'][m];token=sampler.run(packet,seeds[mapping.long()],positions[inds])
        control[0].copy_(sampler.route);control[1].copy_(paths[0].route.to(torch.int64)+paths[1].route.to(torch.int64));control[2:].copy_(token.reshape(-1))
    dist.broadcast(control,src=dist.get_global_rank(group,0),group=group)
    route,sparse_ranks=control[:2].tolist();fallback=centralized_fallback(route,sparse_ranks)
    token=control[2:].clone();stats=state['shapes'][str(m)];state['counts']['attempted']+=1
    if fallback:stats['global_fallback']+=1
    else:
        stats['global_fast']+=1;stats['both_sparse_global_fast']+=1;stats['compact_certified']+=int(route==0);stats['candidate_native']+=int(route==1)
    if fallback or mode=='audit':
        pos=positions[inds]
        args=(ib.expanded_idx_mapping,ib.idx_mapping,ib.idx_mapping_np,pos,ib.input_ids[inds],ib.expanded_local_pos,ib.seq_lens_cpu_upper_bound.numpy())
        ref=self.model_state.compute_sample_logits(x)
        if ref is None or tuple(ref.shape)!=(m,n) or ref.dtype!=torch.float16:raise RuntimeError('actual TP2 Stock must return full logits on both ranks')
    if fallback:
        # Fail closed using the original distributed reference; only rank 0 samples.
        if rank==0:
            native_token,filtered=old_sample(s,ref.clone(),*args,return_logprobs=False);token.copy_(native_token.reshape(-1))
        dist.broadcast(token,src=dist.get_global_rank(group,0),group=group)
    if mode=='audit':
        local_ref=state['stock'](x);bad={'local_stock':bits_bad(local_ref,ref[:,rank*state['s']:(rank+1)*state['s']].contiguous())}
        if rank==0:
            bad.update(audit_shards(paths,packet,ref,opt,cap,n))
            # Check both rank-zero full-shard reference GEMMs against real TP2.
            for j,path in enumerate(paths):bad[f'central_stock{j}']=bits_bad(path.stock(x),ref[:,j*state['s']:(j+1)*state['s']].contiguous())
            if not fallback:filtered=sampler.materialize(sampler.keys)
            ref_token,ref_filtered=old_sample(s,ref.clone(),*args,return_logprobs=False)
            bad['filter']=int((filtered.contiguous().view(torch.int32)!=ref_filtered.contiguous().view(torch.int32)).sum().item());bad['token']=int((token.reshape(-1)!=ref_token.reshape(-1)).sum().item())
            union=sum(int(path.packed_count.item()) for path in paths);stats['union_sum']+=union;stats['union_max']=max(stats['union_max'],union)
        else:
            # Validation only: check rank1's original RNG/metadata as well.
            ref_token,_=old_sample(s,ref.clone(),*args,return_logprobs=False)
            bad['token']=int((token.reshape(-1)!=ref_token.reshape(-1)).sum().item())
        error=sum(bad.values());state['bad']+=error;stats['audited']+=1;stats['sparse']+=int(sparse_ranks==2);stats['sparse_global_fast']+=int(not fallback)
        for k,v in bad.items():state['counts']['bad_'+k]+=v
        if agree(error!=0,h.device):
            save();raise RuntimeError(f'centralized TP2 validation failed rank={rank}: {bad}')
    else:stats['sparse']+=int(sparse_ranks==2)
    num_sampled,num_rejected=get_num_sampled_and_rejected(ib.seq_lens.new_ones(ib.num_reqs),ib.seq_lens,ib.cu_num_logits,ib.idx_mapping,s.req_states.prefill_len.gpu)
    return SamplerOutput(sampled_token_ids=token.view(-1,1),logprobs_tensors=None,num_nans=None,num_sampled=num_sampled,num_rejected=num_rejected,sampling_mask_tensors=None),num_sampled,num_rejected
