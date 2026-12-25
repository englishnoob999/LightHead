"""Mapped EAGLE3 TP2 greedy draft: certified local winner, compact merge.

No full-logit communication, target-vocabulary expansion, host readback or
conditional collective. Each shard's unresolved rows use its original
actual-M native head before the unconditional two-word winner merge.
"""
import functools
import os
from contextvars import ContextVar

import torch
import triton as tr

from .draft_kernels import interval_packet,exact_packet,dense_winners,merge_packets
from .draft_policy import buckets
from .speculative import shard_range
from lighthead.integration.graph_runtime.conditional import capture_if
from lighthead.integration.vllm.speculative import stage_speculative_input,draft_enabled,draft_configuration_issue,valid_draft_targets
from lighthead.native.lt_backend.greedy_direct import _bound_candidates


class DraftBucket:
    """Bound-only seed/terminal vote, then directed rescore of pending rows.

    Padded M is safe: the certificate uses a shape-independent error bound;
    unresolved rows never use a padded native GEMM as their reference.
    """
    def __init__(self,head,x,packet,targets,vocab,seed_count,*,global_cutoff=False):
        self.head=head;self.x=x;self.packet=packet;self.targets=targets;self.vocab=vocab
        self.seed_count=seed_count;self.m,self.d=x.shape;self.n=head.n
        self.actual=torch.full((),self.m,device=x.device,dtype=torch.int32)
        self.force=torch.zeros((),device=x.device,dtype=torch.bool)
        self.enabled=torch.ones(1,device=x.device,dtype=torch.bool)
        self.global_cutoff=global_cutoff;self.group=None;self.graph=None

    def cutoff(self,t,bad):
        if self.group is not None:
            from .global_threshold import share_cutoff
            share_cutoff(t,bad,self.force,self.group,actual_m=self.actual)

    def execute(self,if_body):
        x,h,m,n,d=self.x,self.head,self.m,self.n,self.d
        s=self.seed_count;dev=x.device
        state=h.candidates_dynamic(x,m*s,s,rowwise=True,seed_mode='rowwise',
            if_body=if_body,actual_m=self.actual,
            threshold_reduce=self.cutoff if self.global_cutoff else None)
        done=torch.empty(m,device=dev,dtype=torch.bool)
        cap=max(128,s)
        interval_packet[(m,)](state['seed'],state['seed_lower'],state['seed_upper'],
            state['terminal_ids'],state['terminal'],state['counts'],state['lower'],
            state['upper'],state['mask'],state['bad'],self.targets,self.force,self.actual,
            self.packet,done,n,self.vocab,s,cap,tr.next_power_of_2(cap),num_warps=4)
        # The first pass needs a point-valued winner only; losing intervals
        # can be arbitrarily wide if they cannot beat that candidate.
        cap=max(256,s)
        keys=torch.empty((m,cap),device=dev,dtype=torch.int32)
        lower=torch.empty((m,cap),device=dev,dtype=torch.float32);upper=torch.empty_like(lower)
        pending=((~done)&(state['bad']==0)&(state['terminal']>=0)&(state['terminal']+s<=cap)).any()&~self.force
        bd=tr.next_power_of_2(d);tile=min(4,max(1,8192//bd));cta=min(16,tr.cdiv(cap,tile))
        def direct():
            _bound_candidates[(cta,m)](x,h.w,state['hn'],h.wn,state['seed'],state['seed_lower'],
                state['seed_upper'],state['terminal_ids'],state['terminal'],state['counts'],
                state['mask'],state['lower'],state['upper'],state['bad'],done,self.force,
                self.enabled,self.targets,keys,lower,upper,n,d,s,cap,h.acc,bd,tile,cta,
                True,REUSE_SEED=True,num_warps=4,enable_fp_fusion=False)
            exact_packet[(m,)](keys,lower,upper,state['terminal'],state['counts'],state['bad'],
                self.actual,self.force,self.packet,done,self.vocab,s,cap,tr.next_power_of_2(cap),num_warps=4)
        if_body(pending,direct)

    def warm(self):
        side=torch.cuda.Stream(device=self.x.device);side.wait_stream(torch.cuda.current_stream(self.x.device))
        with torch.cuda.stream(side):self.execute(lambda pred,body:body())
        torch.cuda.current_stream(self.x.device).wait_stream(side);torch.cuda.synchronize(self.x.device)

    def capture(self,group=None):
        self.group=group
        if group is not None:self.warm()
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):self.execute(lambda pred,body:capture_if(self.graph,pred,body))

    def replay(self,hidden,force=False):
        stage_speculative_input(self.x,hidden)
        self.actual.fill_(hidden.shape[0]);self.force.fill_(force)
        self.graph.replay()


class DraftNative:
    """Original actual-M local projection, only for rows lacking a proof."""
    def __init__(self,x,packet,targets,stock,*,conditional,pool=None):
        self.x=x;self.packet=packet;self.targets=targets;self.stock=stock
        self.conditional=conditional;self.graph=torch.cuda.CUDAGraph()
        side=torch.cuda.Stream(device=x.device);side.wait_stream(torch.cuda.current_stream(x.device))
        with torch.cuda.stream(side):
            self.packet.fill_(-1);self.dense()
        torch.cuda.current_stream(x.device).wait_stream(side);torch.cuda.synchronize(x.device)
        with torch.cuda.graph(self.graph,pool=pool):
            if conditional:capture_if(self.graph,(self.packet<0).any(),self.dense)
            else:
                self.packet.fill_(-1);self.dense()

    def dense(self):
        dense_winners(self.stock(self.x),self.targets,self.packet)

    def replay(self):self.graph.replay()


class DraftProjection:
    def __init__(self,x,packet,paths,dispatch,native,gather,rank,shadow):
        self.x=x;self.packet=packet;self.paths=paths;self.dispatch=dispatch
        self.native=native;self.gather=gather;self.rank=rank;self.shadow=shadow
        self.in_sample=ContextVar('lighthead_tp2_draft',default=False)
        self.steps=0;self.rows=0;self.checked=0;self.mismatches=0;self.certified=0
        self.forced=0;self.timings={};self.logged=set()
        self.proof_count=torch.zeros((),device=x.device,dtype=torch.int64) if shadow else None

    def project(self,hidden,*,force=False,diagnose=False):
        m=hidden.shape[0];q=self.dispatch.get(m)
        if m not in self.native:return None
        # These are replicated draft batch geometry and capture state, never
        # a decision derived from values on one rank.
        if hidden.ndim!=2 or hidden.shape[1]!=self.x.shape[1] or hidden.dtype!=self.x.dtype or hidden.device!=self.x.device:
            raise RuntimeError('TP2 draft hidden state contract changed after qualification')
        if torch.cuda.is_current_stream_capturing():return None
        p=self.paths.get(q)
        if p is not None:p.replay(hidden,force=force)
        else:
            self.x[:m].copy_(hidden)
            self.packet[:m].fill_(-1)
        if diagnose and p is not None:
            self.proof_count.add_((self.packet[:m]>=0).sum())
        self.native[m].replay()
        # Exactly one 64-bit word per real row and per rank. No .item(),
        # .tolist(), host branch or conditional NCCL in the timed route.
        out=merge_packets(self.gather(self.packet[:m].view(m,1),dim=-1))
        return out

    def record(self,m,q):
        self.steps+=1;self.rows+=m
        if m not in self.logged:
            self.logged.add(m)
            print(f'[LightHead] TP2 speculative draft replay M={m} Q={q or m} mode={"certified" if q else "native_compact"} rank={self.rank}',flush=True)

    def compare(self,token,reference,m,events=None):
        self.checked+=token.numel()
        self.certified=int(self.proof_count.item())
        self.mismatches+=int((token!=reference).sum().item())
        if self.steps==1 or self.steps%32==0 or self.mismatches:
            print(f'[LightHead] TP2 speculative draft shadow checked={self.checked} mismatch={self.mismatches} certified_local_rows={self.certified} rank={self.rank} forced_steps={self.forced}',flush=True)
        if events is not None:
            a,b,c=events
            c.synchronize()
            n,lh,stock=self.timings.get(m,(0,0.,0.))
            n+=1;lh+=a.elapsed_time(b)*1000;stock+=b.elapsed_time(c)*1000
            self.timings[m]=(n,lh,stock)
            print(f'[LightHead] TP2 draft paired timing rank={self.rank} M={m} samples={n} lh_us={lh/n:.1f} stock_us={stock/n:.1f}',flush=True)
        if self.mismatches:raise RuntimeError('TP2 mapped greedy draft shadow mismatch')


def prepare_tp2_draft(runner,spec,cfg,rank,agree,old_apply,gather):
    """Install only the reviewed greedy EAGLE3 sample_draft consumer.

    Preparation is collectively admitted. An unsupported shape stays on the
    original vLLM path, while a failed certificate takes GPU-local Native.
    """
    tp=2;dev=runner.device
    if not draft_enabled(spec,tp=2):
        print(f'[LightHead] TP2 speculative draft rank={rank} Stock only: greedy EAGLE3 draft contract not enabled',flush=True)
        return None
    api_issue=None
    try:
        from vllm.v1.worker.gpu.spec_decode.eagle.speculator import EagleSpeculator
        from vllm.model_executor.models.llama_eagle3 import Eagle3LlamaForCausalLM
        from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax
    except ImportError as e:api_issue=str(e)
    if agree(api_issue is None,dev)!=2:
        print(f'[LightHead] TP2 speculative draft rank={rank} Stock only: {api_issue or "peer draft API"}',flush=True);return None
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from lighthead.integration.vllm.contract import projection_issues
    from lighthead.integration.public_runtime import eligible_runner,asset_for,final_norm
    from lighthead.data.checkpoint_tools.capture import digest
    from lighthead.integration.vllm.shard import build_shard_head
    from lighthead.integration.vllm.greedy_policy import speculative_draft_seed_count

    drafter=runner.speculator
    why=None
    try:
        if spec.method!='eagle3':raise ValueError('TP2 draft currently supports EAGLE3')
        reason=draft_configuration_issue(drafter,EagleSpeculator)
        if reason:raise ValueError(reason)
        mc=drafter.draft_model_config;model=drafter.model
        if type(model) is not Eagle3LlamaForCausalLM:raise ValueError('unsupported EAGLE3 draft class')
        reason,limit=eligible_runner(runner,verification=False,model_config=mc,validate_model=False,layout_performance=True)
        if reason:raise ValueError(reason)
        lm=model.lm_head;lp=model.logits_processor;w=lm.weight
        n=int(model.config.draft_vocab_size);vocab=int(model.config.vocab_size)
        stride=int(lm.num_embeddings_per_partition);d=int(model.config.hidden_size)
        start,end=shard_range(n,stride,tp,rank)
        issues=projection_issues(model,mc.hf_config,lm,lp,shape=(stride,d),vocab=n,tp=tp,
            model_dtype=mc.dtype,allowed_dtypes=(torch.float16,),
            quant_methods=(UnquantizedEmbeddingMethod,UnquantizedLinearMethod),require_tied=False,performance=True)
        if issues:raise ValueError('; '.join(issues))
        si=lm.shard_indices
        if (si.org_vocab_start_index!=start or si.org_vocab_end_index!=end
            or si.num_org_vocab_padding!=stride-(end-start) or lm.num_added_embeddings!=0
            or lm.org_vocab_size_padded!=tp*stride):raise ValueError('draft shard layout')
        offsets=model.draft_id_to_target_id
        targets=torch.arange(n,device=w.device,dtype=torch.int64)
        if offsets is not None:
            if offsets.shape!=(n,) or offsets.dtype!=torch.int64:raise ValueError('invalid draft map shape')
            targets=targets+offsets
        elif n!=vocab:raise ValueError('missing draft-to-target map')
        if not valid_draft_targets(targets.tolist(),n,vocab):raise ValueError('invalid draft-to-target map')
        targets=targets[start:end].to(torch.int32).contiguous()
        real_w=w[:end-start]
        limit=min(int(limit),max(cfg['batch_sizes']))
        if limit<1:raise ValueError('no draft shape')
    except (AttributeError,ValueError,RuntimeError,TypeError,KeyError) as e:why=str(e)
    if agree(why is None,dev)!=2:
        print(f'[LightHead] TP2 speculative draft rank={rank} Stock only: {why or "peer contract"}',flush=True);return None

    # This is an installed API witness, not an assumption about NaN or
    # all--inf handling. In these cases the original full mapped logits
    # retain unmapped -inf entries and the first target ID wins.
    tie_probe=torch.full((4,vocab),-torch.inf,device=w.device,dtype=w.dtype)
    tie_probe[0,1]=2.;tie_probe[0,-1]=2.
    tie_probe[1,1]=float('nan')
    tie_probe[2,1]=float('inf');tie_probe[2,-1]=float('inf')
    tie_probe[3].fill_(float('nan'))
    tie_ok=torch.equal(greedy_argmax(tie_probe),torch.tensor([1,0,1,0],device=w.device,dtype=torch.int64))
    del tie_probe
    if agree(tie_ok,dev)!=2:
        print(f'[LightHead] TP2 speculative draft rank={rank} Stock only: native tie/NaN convention',flush=True);return None

    def stock(x):return old_apply(lp,lm,x,None)
    def reference(x):return greedy_argmax(drafter.compute_draft_logits(x,0))
    x=torch.zeros((limit,d),device=w.device,dtype=w.dtype)
    packet=torch.full((limit,),-1,device=w.device,dtype=torch.int64)
    mode=os.getenv('LIGHTHEAD_TP2_SPEC_DRAFT_MODE','native')
    if mode not in ('native','certified'):raise ValueError('invalid TP2 draft mode')
    # The native compact path is independently useful, even if optional
    # quantization/metadata or a GPU kernel does not qualify.
    head=None
    certified=(mode=='certified' and d%256==0 and end-start>=4096
               and isinstance(lm.quant_method,(UnquantizedEmbeddingMethod,UnquantizedLinearMethod))
               and cfg['variant'] in ('progressive_int5','progressive_int6','progressive_int7')
               and not getattr(torch.backends.cuda.matmul,'allow_fp16_accumulation',False))
    if agree(certified,dev)==2:
        # Keep room for existing target graphs and the requested KV cache.
        free,_=torch.cuda.mem_get_info(w.device)
        cache=getattr(runner,'cache_config',None)
        kv=getattr(cache,'kv_cache_memory_bytes',None) or 8*1024**3
        estimate=real_w.numel()*4+sum(buckets(limit))*(end-start)*36
        mem_ok=free>kv+estimate+2*1024**3
        if agree(mem_ok,dev)==2:
            problem=None
            try:
                wh=digest(real_w)
                _,asset=asset_for(real_w,final_norm(model,mc.hf_config,performance=True),wh,cfg['asset_cache'])
                from lighthead.core.metadata.memory import MetadataMemoryGuard
                guard=MetadataMemoryGuard(w.device)
                head,_=build_shard_head(real_w,asset,cfg['variant'],ctas=cfg['ctas'],warps=cfg['warps'],
                    pipeline=cfg['pipeline'],seed_backend=cfg['seed_backend'],memory_guard=guard)
                head.sample_k=1;head.configure_initial_norms(True)
                del asset
            except (RuntimeError,ValueError) as e:problem=str(e)
            if agree(head is not None,dev)!=2:
                head=None
                print(f'[LightHead] TP2 draft optional certificate unavailable rank={rank}: {problem or "peer metadata"}',flush=True)
        else:print(f'[LightHead] TP2 draft certificate skipped rank={rank}: memory budget; Native compact retained',flush=True)

    paths={};dispatch={}
    if head is not None:
        from .collective_graph import new_graph_group
        seed=speculative_draft_seed_count(cfg['seed_count'],direct=True)
        global_enabled=os.getenv('LIGHTHEAD_TP2_SPEC_GLOBAL_CUTOFF','1')!='0'
        group=new_graph_group(rank) if global_enabled and limit>=16 else None
        for q in buckets(limit):
            p=DraftBucket(head,x[:q],packet[:q],targets,vocab,seed,global_cutoff=group is not None and q>=16)
            problem=None
            try:p.warm()
            except Exception as e:problem=str(e)
            if agree(problem is None,dev)!=2:
                print(f'[LightHead] TP2 draft certificate unavailable Q={q} rank={rank}: {problem or "peer warmup"}',flush=True);continue
            # No rank-local recovery after entering a captured collective.
            if p.global_cutoff:
                p.capture(group)
                paths[q]=p
            else:
                problem=None
                try:p.capture()
                except Exception as e:problem=str(e)
                if agree(problem is None,dev)==2:paths[q]=p
                else:print(f'[LightHead] TP2 draft certificate capture Q={q} rank={rank} unavailable: {problem or "peer capture"}',flush=True)
        from lighthead.integration.shape_policy import dispatch_shapes
        dispatch=dispatch_shapes(paths,padding=True)
    native={};pool=torch.cuda.graph_pool_handle()
    for m in range(1,limit+1):
        p=None;problem=None
        try:p=DraftNative(x[:m],packet[:m],targets,stock,conditional=m in dispatch,pool=pool)
        except Exception as e:problem=str(e)
        if agree(p is not None,dev)==2:native[m]=p
        else:
            dispatch.pop(m,None)
            print(f'[LightHead] TP2 draft native capture M={m} rank={rank} unavailable: {problem or "peer capture"}',flush=True)

    projection=DraftProjection(x,packet,paths,dispatch,native,gather,rank,os.getenv('LIGHTHEAD_SPEC_TARGET_SHADOW')=='1')
    for m in tuple(native):
        native_ok=True;certificate_ok=True
        gen=torch.Generator(device=w.device).manual_seed(27151+m)
        for scale in (.125,1.):
            z=torch.randn((m,d),device=w.device,dtype=w.dtype,generator=gen)*scale
            # Validate physical projection and original mapped greedy consumer.
            # The sparse arithmetic certificate assumes the reviewed FP16
            # F.linear semantics; Native compact only needs the actual head.
            raw=stock(z)
            full=model.logits_processor(lm,z)
            local_ok=(full is not None and full.shape==(m,n) and full.dtype==torch.float16 and raw.dtype==torch.float16
                     and torch.equal(full[:,start:end].contiguous().view(torch.int16),
                                     raw[:,:end-start].contiguous().view(torch.int16)))
            if agree(local_ok,dev)!=2:
                native_ok=False;break
            expected=reference(z)
            native_ok &= torch.equal(projection.project(z,force=True),expected)
            if m in dispatch:
                certificate_ok &= torch.equal(raw.contiguous().view(torch.int16),torch.nn.functional.linear(z,w).view(torch.int16))
                certificate_ok &= torch.equal(projection.project(z),expected)
        if m==1 and agree(native_ok,dev)==2:
            for fill in (0.,float('nan')):
                z=torch.full((1,d),fill,device=w.device,dtype=w.dtype)
                expected=reference(z)
                native_ok &= torch.equal(projection.project(z,force=True),expected)
        # Prefer an independently qualified compact Native path over disabling
        # the shape if only the optional certificate route failed.
        dense_both=agree(native_ok,dev)==2
        cert_both=agree(certificate_ok,dev)==2
        if not dense_both:
            print(f'[LightHead] TP2 draft native qualification failed M={m} rank={rank}',flush=True)
            native.pop(m);dispatch.pop(m,None)
        elif not cert_both:
            dispatch.pop(m,None)
            print(f'[LightHead] TP2 draft certificate qualification failed M={m} rank={rank}; Native compact retained',flush=True)
    if not native:
        print(f'[LightHead] TP2 speculative draft rank={rank} Stock only: no qualified shape',flush=True);return None

    propose=drafter.propose;sample_draft=drafter.sample_draft
    @functools.wraps(propose)
    def live_propose(*args,**kwargs):
        if kwargs.get('dummy_run') or kwargs.get('is_profile'):return propose(*args,**kwargs)
        flag=projection.in_sample.set(True)
        try:return propose(*args,**kwargs)
        finally:projection.in_sample.reset(flag)

    @functools.wraps(sample_draft)
    def sample(hidden_states,sample_src_positions,idx_mapping,temperature,seeds,
                draft_step,draft_logits,spec_step_idx=0,num_steps=1):
        args=(hidden_states,sample_src_positions,idx_mapping,temperature,seeds,draft_step,draft_logits,spec_step_idx,num_steps)
        if projection.in_sample.get() and draft_logits is None and drafter.acceptance_estimator is None:
            m=hidden_states.shape[0]
            force=projection.shadow and projection.steps%32==31
            timed=projection.shadow and not force and projection.steps%32==0
            events=[torch.cuda.Event(enable_timing=True) for _ in range(3)] if timed else None
            if events:events[0].record()
            token=projection.project(hidden_states,force=force,diagnose=projection.shadow)
            if token is not None:
                if events:events[1].record()
                projection.record(m,projection.dispatch.get(m))
                if projection.shadow:
                    # Count proofs BEFORE the Native graph overwrites the
                    # packet. Do not time the diagnostic host transfer.
                    if force:projection.forced+=1
                    expected=sample_draft(*args)
                    if events:events[2].record()
                    projection.compare(token,expected,m,events)
                return token
        return sample_draft(*args)
    drafter.propose=live_propose;drafter.sample_draft=sample
    print(f'[LightHead] TP2 speculative draft rank={rank} ready M={sorted(native)}',flush=True)
    print(f'[LightHead] TP2 draft rank={rank} certified Q={sorted(paths)} actual M={sorted(dispatch)}; compact Native M={sorted(set(native)-set(dispatch))}',flush=True)
    return projection
