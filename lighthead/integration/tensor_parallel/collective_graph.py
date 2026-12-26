"""One fixed-shape TP2 CUDA graph: local head -> NCCL gather -> sampler.

No NCCL operation may be inside a conditional node. Both ranks must replay
THIS collective capture on every live sampler invocation, including bypass.
Host dispatch of the original distributed fallback happens after one readback.
"""
from datetime import timedelta
import os
from time import perf_counter
import torch
import triton as tr
import torch.distributed as dist
from lighthead.integration.graph_runtime.lifecycle import warmup_stream,eager_branch,capture_branches
from .sync_kernels import attach_metadata,decision
from .sync_wire import rank_major_to_rows


def new_graph_group(rank):
    # Dedicated communicator: avoid mixing vLLM transformer/stock collectives
    # with a separately captured head collective on the same communicator.
    if not dist.is_initialized() or dist.get_world_size()!=2 or dist.get_rank()!=rank:
        raise RuntimeError('full_gather_graph requires exactly two world ranks in vocabulary order')
    return dist.new_group(ranks=[0,1],backend='nccl',timeout=timedelta(seconds=180))


class CollectiveHeadGraph:
    def __init__(self,path,sampler,group,profile=False,*,padding=False,skip_padding_rows=False,capture=True,diagnostic_no_collectives=False,diagnostic_conditional="real"):
        cut=os.getenv('LIGHTHEAD_TP2_STARTUP_CUT')
        if diagnostic_conditional not in ("real","omit","empty","keep_tiled","keep_dense","keep_sampler","keep_dense_gemm","keep_dense_post","keep_dense_no_topk"):
            raise ValueError('invalid conditional replay control')
        if diagnostic_conditional!="real" and (not diagnostic_no_collectives or
                cut!={"omit":"single_replay_no_if","empty":"single_replay_empty_if","keep_tiled":"single_replay_keep_tiled","keep_dense":"single_replay_keep_dense","keep_sampler":"single_replay_keep_sampler","keep_dense_gemm":"single_replay_keep_dense_gemm","keep_dense_post":"single_replay_keep_dense_post","keep_dense_no_topk":"single_replay_keep_dense_no_topk"}[diagnostic_conditional]):
            raise ValueError('conditional replay control requires local Stock-only graph')
        if diagnostic_no_collectives and (cut not in ('single_replay_local','single_replay_no_if','single_replay_empty_if','single_replay_keep_tiled','single_replay_keep_dense','single_replay_keep_sampler','single_replay_keep_dense_gemm','single_replay_keep_dense_post','single_replay_keep_dense_no_topk') or
                os.getenv('LIGHTHEAD_TP2_INITIALIZED_STOCK')!='1' or not capture):
            raise ValueError('local-only replay graph is a Stock-only diagnostic')
        self.diagnostic_no_collectives=diagnostic_no_collectives
        self.diagnostic_conditional=diagnostic_conditional
        self.diagnostic_predicates=[]
        self.diagnostic_retained=0
        self.path=path;self.sampler=sampler;self.group=group
        m=path.m;k=path.packet_cap;dev=path.x.device
        if path.graph is not None or sampler.graph is not None:
            raise ValueError('construct uncaptured local head and sampler for composite graph')
        if sampler.sync_rows!=m or sampler.m!=m or sampler.local_cap!=k or sampler.k>k or (sampler.k!=k and not sampler.sync_allow_pad):
            raise ValueError('fixed M and wire capacity required for collective capture')
        if dist.get_world_size(group)!=2 or str(dist.get_backend(group))!='nccl':
            raise RuntimeError('two-rank NCCL group required')
        self.global_threshold=getattr(path,'global_threshold',False)
        if self.global_threshold:path.threshold_group=group
        self.dynamic=sampler.dynamic;self.m=m;self.k=k;self.width=k+4+(3 if self.dynamic else 0);self.enabled=torch.ones((),device=dev,dtype=torch.bool)
        self.seeds=torch.zeros(m,device=dev,dtype=torch.int64);self.pos=torch.zeros_like(self.seeds)
        self.identity=torch.arange(m,device=dev,dtype=torch.int64)
        self.wire=torch.empty((m,self.width),device=dev,dtype=torch.int64)
        self.rank_major=torch.empty((2*m,self.width),device=dev,dtype=torch.int64)
        sampler.packet=self.rank_major;sampler.sync_rank_major=True
        if self.dynamic:path.runtime_k=sampler.K
        self.query_fallback=getattr(path,'row_fallback',False)
        self.actual_m=torch.full((),m,device=dev,dtype=torch.int32) if padding else None
        sampler.wire_actual_m=self.actual_m
        if self.query_fallback:
            path.actual_m=self.actual_m if skip_padding_rows else None
        self.readback=torch.empty(8 if self.query_fallback else 4,device=dev,dtype=torch.int32)
        self.readback_mode=os.getenv('LIGHTHEAD_TP2_DECISION_READBACK','blocking')
        if self.readback_mode not in ('blocking','pinned_event'):
            raise ValueError('invalid LIGHTHEAD_TP2_DECISION_READBACK')
        # Pinned host scratch is private to this fixed-shape graph. There is
        # an explicit event wait before reading, and before another replay
        # can overwrite it. This is not optimistic/nonblocking token return.
        self.host_readback=(torch.empty(self.readback.shape,device='cpu',dtype=torch.int32,pin_memory=True)
                            if self.readback_mode=='pinned_event' else None)
        self.readback_event=torch.cuda.Event() if self.host_readback is not None else None
        self.graph=torch.cuda.CUDAGraph() if capture else None
        self.events=[torch.cuda.Event(enable_timing=True,external=True) for _ in range(6)] if profile else None
        self.profile_start=torch.cuda.Event(enable_timing=True) if profile else None
        self.last_profile={}
        # Warm up exactly the operation sequence that will be captured, on a
        # non-default stream; initialize NCCL and compile Triton/Humming first.
        with warmup_stream(dev) as side:
            for _ in range(3):self.execute(eager_branch,warm=True)
        # All ranks construct this graph exactly once and in the same order.
        if capture:
            if self.diagnostic_no_collectives:
                if not self.global_threshold:raise ValueError('local replay requires global-threshold path')
                # Keep identical eager NCCL warmup. Remove only captured
                # collectives from this first (disabled-only) diagnostic graph.
                path.diagnostic_local_threshold=True
                if diagnostic_conditional.startswith("keep_dense_"):
                    path.diagnostic_dense_component=diagnostic_conditional.removeprefix("keep_dense_")
            if diagnostic_conditional not in ("real","omit"):
                self.diagnostic_dummy=torch.zeros((),device=dev,dtype=torch.int32)
            with capture_branches(self.graph) as if_body:
                if diagnostic_conditional=="real":
                    self.execute(if_body)
                else:
                    def diagnostic_branch(region):
                        def branch(pred,body):
                            # Retain actual predicates and preserve IF topology.
                            self.diagnostic_predicates.append(pred.reshape(()))
                            kind="sampler" if region=="sampler" else body.__name__
                            if diagnostic_conditional=="keep_"+kind or (kind=="dense" and diagnostic_conditional.startswith("keep_dense_")):
                                self.diagnostic_retained+=1
                                if_body(pred,body)
                            elif diagnostic_conditional!="omit":
                                if_body(pred,lambda:self.diagnostic_dummy.add_(0))
                        return branch
                    self.execute(diagnostic_branch("head"),sampler_if_body=diagnostic_branch("sampler"))
        self.path.stats.zero_()

    def execute(self,if_body,warm=False,*,sampler_if_body=None):
        p=self.path;s=self.sampler
        if self.events:self.events[0].record()
        packet=p.execute(if_body,warm=warm)
        if self.events:self.events[1].record()
        attach_metadata(packet,self.seeds,self.identity,self.pos,self.identity,self.wire,enabled=self.enabled,params=(s.K,s.P,s.temperature) if self.dynamic else None,actual_m=self.actual_m)
        # Disabled ranks send a zero header AND zero payload, independent of
        # stale static buffers. The NCCL node is unconditional, even on bypass.
        if self.events:self.events[2].record()
        if self.diagnostic_no_collectives and not warm:
            # Both ranks are disabled at the sole allowed replay; duplicate
            # the zero wire locally, preserving shape and decoder work.
            self.rank_major[:self.m].copy_(self.wire)
            self.rank_major[self.m:].copy_(self.wire)
        else:
            dist.all_gather_into_tensor(self.rank_major,self.wire,group=self.group)
        if self.events:self.events[3].record()
        # Decode directly in rank-major layout: no transpose or packet copy.
        s.execute_deferred(if_body if sampler_if_body is None else sampler_if_body)
        if self.events:self.events[4].record()
        if self.query_fallback:
            from .sync_kernels import query_decision
            query_decision(s.sync_ready,s.route,p.route,p.packed_count,s.row_kind,s.query_sampler_retry,self.readback,self.actual_m)
        else:
            decision(s.sync_ready,s.route,p.route,p.packed_count,self.readback)
        if self.events:
            self.events[5].record()
            if self.query_fallback:
                # One tiny diagnostic reduction after the timed graph span.
                from .global_threshold import candidate_summary
                self.candidate_counts=candidate_summary(self.path.state,self.actual_m)

    def replay(self,eligible,hidden=None,indices=None,seeds=None,mapping=None,positions=None,*,force_local=False,states=None,wait=True):
        if self.diagnostic_no_collectives and eligible:
            raise RuntimeError('local-only diagnostic cannot replay an eligible request')
        t0=perf_counter() if self.events else 0
        if self.events:self.profile_start.record()
        self.enabled.fill_(eligible);self.path.force.fill_(force_local or not eligible)
        real=indices.numel() if eligible else self.m
        if eligible and (not 1<=real<=self.m or (real!=self.m and self.actual_m is None)):
            raise ValueError('invalid collective graph real rows')
        if self.actual_m is not None and not eligible:self.actual_m.fill_(self.m)
        if eligible:
            # Stage dynamic vLLM input addresses outside capture. No host
            # read or new static graph on shape changes. The source tensors
            # are consumed on the caller stream before graph launch.
            if self.dynamic and states is not None:
                from lighthead.sampling.kernels import stage_request
                stage_request(hidden,indices,seeds,mapping,positions,self.path.x,self.seeds,self.pos,self.sampler,states,self.actual_m)
            elif self.actual_m is not None:
                from lighthead.sampling.kernels import stage_inputs
                d=self.path.d
                stage_inputs[(self.m,)](hidden,indices,seeds,mapping,positions,self.path.x,self.seeds,self.pos,d,tr.next_power_of_2(d),real,self.actual_m,num_warps=4)
            else:
                torch.index_select(hidden,0,indices,out=self.path.x)
                self.seeds.copy_(seeds.index_select(0,mapping))
                self.pos.copy_(positions.index_select(0,indices))
        t1=perf_counter() if self.events else 0
        self.graph.replay()
        if not wait:
            # A separately captured local Native fallback consumes the GPU
            # decision and writes the final token on this same stream.
            # The caller must queue it before returning sampler outputs.
            return None
        t2=perf_counter() if self.events else 0
        # The decision must be available before CPU code can choose the
        # original distributed Native fallback. A pinned transfer and event
        # narrow the wait to the queued D2H, but do not remove the dependency
        # on earlier transformer kernels or the common NCCL gather.
        predecessor_pending=(not self.profile_start.query()) if self.events else False
        if self.host_readback is not None:
            self.host_readback.copy_(self.readback,non_blocking=True)
            self.readback_event.record()
            copy_enqueued=perf_counter() if self.events else 0
            self.readback_event.synchronize()
            copy_done=perf_counter() if self.events else 0
            result=self.host_readback.tolist()
        else:
            copy_enqueued=copy_done=None
            result=self.readback.tolist()
        if self.events:
            t3=perf_counter();e=self.events
            self.last_profile=dict(zip(('local_head_gpu','metadata_gpu','nccl_gpu','sampler_gpu','decision_gpu'),(a.elapsed_time(b)*1000 for a,b in zip(e,e[1:]))))
            self.last_profile.update(graph_gpu=e[0].elapsed_time(e[-1])*1000,pre_graph_gpu=self.profile_start.elapsed_time(e[0])*1000,head_span_gpu=self.profile_start.elapsed_time(e[-1])*1000,stage_host=(t1-t0)*1e6,replay_host=(t2-t1)*1e6,readback_wait_host=(t3-t2)*1e6,total_host=(t3-t0)*1e6)
            # Pending event is sampled AFTER replay submission and BEFORE
            # host readback. It shows if preceding stream work still hasn't
            # retired; no synchronization inserted just to obtain the flag.
            self.last_profile['predecessor_pending_count']=int(predecessor_pending)
            if copy_enqueued is not None:
                self.last_profile.update(decision_enqueue_host=(copy_enqueued-t2)*1e6,
                    decision_event_wait_host=(copy_done-copy_enqueued)*1e6,
                    decision_unpack_host=(t3-copy_done)*1e6)
        if self.query_fallback:
            if self.events:
                qe=self.path.query_events
                self.last_profile.update({name:a.elapsed_time(b)*1000 for name,a,b in zip(('query_primary_gpu','query_sparse_rescue_gpu','query_dense_fallback_gpu'),qe,qe[1:])})
                a,b=self.path.union_events
                self.last_profile['query_union_gpu']=a.elapsed_time(b)*1000
                sa,sb,sc=self.path.seed_events
                self.last_profile.update(seed_projection_gpu=sa.elapsed_time(sb)*1000,seed_interval_gpu=sb.elapsed_time(sc)*1000,seed_total_gpu=sa.elapsed_time(sc)*1000)
                ha,hb,hc,hd,he,hf=self.path.head_events
                self.last_profile.update(coarse_gpu=ha.elapsed_time(hb)*1000,seed_preparation_gpu=hb.elapsed_time(sa)*1000,
                    threshold_gpu=sc.elapsed_time(hc)*1000,initial_screen_gpu=hc.elapsed_time(hd)*1000,
                    refinement_gpu=hd.elapsed_time(he)*1000,validate_gpu=he.elapsed_time(hf)*1000)
                cs=self.candidate_counts.tolist()
                for i,stage in enumerate(('initial','refine1','refine2','refine3')):
                    self.last_profile['candidate_'+stage+'_mean_count']=cs[2*i]/real
                    self.last_profile['candidate_'+stage+'_max_count']=cs[2*i+1]
            self.last_row_counts=result[4:]
            return result[:4]
        return result

    def packet_for_audit(self):
        return rank_major_to_rows(self.rank_major,self.m,self.width)

    def startup_check(self,x,rank,*,phase="full"):
        """Replay the actual collective graph, not an eager surrogate."""
        if phase not in ("bypass","forced","full"):
            raise ValueError("invalid startup replay phase")
        ids=self.identity
        # All ranks execute the same captured graph even for asymmetric tests.
        # Explicit checks with case IDs avoid rank-dependent branching.
        for case in range(1 if phase=="bypass" else 4):
            enabled=case>=2 or (case==1 and rank==0)
            force=case==3 or (case==2 and rank==0)
            ready,route,local,_=self.replay(enabled,x,ids,self.seeds,ids,self.pos,force_local=force)
            if ready!=int(case>=2) or route!=3 or (force and local!=0):
                raise RuntimeError(f'collective graph forced bypass/fallback failed case={case}: {(ready,route,local)}')
        if phase=="full" and self.actual_m is not None and self.m>1:
            # Validate the live padded graph and disagreement fail-closed on
            # both ranks, including the unconditional NCCL nodes.
            for mismatch in (False,True):
                real=self.m if mismatch and rank==1 else self.m-1
                sub=ids[:real]
                ready,route,_,_=self.replay(True,x,sub,self.seeds,sub,self.pos,force_local=True)
                if ready!=int(not mismatch) or route!=3:
                    raise RuntimeError(f'padded collective check failed {mismatch=}: {(ready,route)}')
            self.actual_m.fill_(self.m)
        if phase=="full" and self.global_threshold and self.dynamic:
            # Exercise the actual MAX+gather graph even when ranks disagree
            # about the dynamic top-k. The shared cutoff must never escape
            # metadata validation and return a sampled result on mismatch.
            # Use one real row with different *valid* K on each rank.
            if self.k>1:
                self.sampler.K.fill_(1+rank)
                try:
                    ready,route,_,_=self.replay(True,x,ids,self.seeds,ids,self.pos,force_local=False)
                    if ready or route!=3:
                        raise RuntimeError(f'dynamic global cutoff K mismatch accepted: {(ready,route)}')
                finally:
                    self.sampler.K.fill_(self.sampler.k)
        self.path.force.zero_();self.enabled.fill_(True);self.path.stats.zero_()
        if self.diagnostic_conditional!="real":
            if phase!="bypass" or not self.diagnostic_predicates or bool(torch.stack(self.diagnostic_predicates).any().item()):
                raise RuntimeError('conditional control omitted a required body or no predicates observed')
            if self.diagnostic_conditional.startswith("keep_") and not self.diagnostic_retained:
                raise RuntimeError('requested conditional body not present')
            print(f"[LightHead] TP2 conditional control rank={rank} M={self.m} mode={self.diagnostic_conditional} predicates={len(self.diagnostic_predicates)} all_false=True retained={self.diagnostic_retained}",flush=True)
        if phase!="full":
            print(f"[LightHead] TP2 startup replay check rank={rank} M={self.m} phase={phase} replays={1 if phase=='bypass' else 4}",flush=True)
