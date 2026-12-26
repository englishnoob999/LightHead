"""Sharded finite-top-k target packets, native stochastic rejection.

Local certificates retain either the local top-K or the top-K of candidates
which survive a certified shared global lower bound (always including seeds).
The union contains every possible global top-K logit, including cutoff ties. The native rejection sampler still receives
original vocabulary indices, temperatures, and RNG metadata. No probabilistic
draft or unbounded top-k is admitted here.
"""
from typing import NamedTuple
from lighthead.integration.shape_policy import dispatch_shapes
from lighthead.integration.vllm.speculative import qualify_speculative_dispatch, stage_speculative_input


def pack_candidates(keys, values, route, local_n, start, vocab, k, wire_cap, *, dtype=None):
    """Fixed-width graph-capturable packet; overflow or malformed rows fail closed."""
    import torch
    dtype=torch.float16 if dtype is None else dtype
    if dtype not in (torch.float16,torch.bfloat16):raise ValueError("native 16-bit wire dtype required")
    if keys.ndim!=2 or keys.shape!=values.shape or not 1<=k<=wire_cap<=keys.shape[1]:
        raise ValueError('invalid speculative packet geometry')
    if not 0<=start<start+local_n<=vocab<2**31:
        raise ValueError('invalid speculative vocabulary shard')
    if keys.is_cuda and keys.shape[1]<=512:
        import triton as tr
        from .speculative_local import _pack_rows
        m,c=keys.shape
        packet=torch.zeros((m,wire_cap+1),device=keys.device,dtype=torch.int64)
        _pack_rows[(m,)](keys,values,route,None,packet,None,local_n,start,vocab,
            k,c,wire_cap,tr.next_power_of_2(c),SCALAR=True,BF16=dtype==torch.bfloat16,num_warps=4 if c<=512 else 8)
        return packet
    # Local candidate scores were produced by the qualified native 16-bit
    # projection. Reject any value that cannot be represented faithfully.
    native=values.to(dtype)
    valid=(keys>=0)&(keys<local_n)&torch.isfinite(native)&(values==native.float())
    pad=(keys==local_n)&torch.isneginf(values)
    scores=torch.where(valid,native,-torch.inf)
    cutoff=scores.topk(k,dim=1).values[:,-1:]
    keep=valid&(scores>=cutoff)
    count=keep.sum(1)
    token_ids=torch.where(keep,keys.long()+start,vocab)
    ids,slots=token_ids.topk(wire_cap,dim=1,largest=False,sorted=True)
    live=ids<vocab
    chosen=torch.where(live,scores.gather(1,slots),-torch.inf)
    duplicate=((ids[:,1:]==ids[:,:-1])&live[:,1:]).any(1)
    good=(route==1)&(valid|pad).all(1)&(count>=k)&(count<=wire_cap)&~duplicate
    bits=chosen.contiguous().view(torch.int16).long()&65535
    payload=(ids<<16)|bits
    return torch.cat((good.long()[:,None],payload),dim=1)


def merge_candidates(packet, vocab, stride, tp, k, wire_cap, *, dtype=None):
    """Return dense-shaped sparse native logits, or a common Stock decision.

    All ranks decode the same all-gathered byte sequence. The materialized
    logits keep the original vocabulary layout, so native Qrita/PyTorch tie
    behavior and the rejection sampler's RNG are unchanged.
    """
    import torch
    dtype=torch.float16 if dtype is None else dtype
    if dtype not in (torch.float16,torch.bfloat16):raise ValueError("native 16-bit wire dtype required")
    if packet.ndim!=2 or packet.shape[1]!=tp*(wire_cap+1) or packet.dtype!=torch.int64:
        raise ValueError('invalid gathered speculative packet')
    if not 1<=k<=wire_cap or not (tp-1)*stride<vocab<=tp*stride:
        raise ValueError('invalid gathered vocabulary geometry')
    rows=packet.shape[0];p=packet.reshape(rows,tp,wire_cap+1)
    payload=p[:,:,1:].contiguous()
    ids=payload>>16
    values=(payload&65535).to(torch.int16).view(dtype)
    starts=torch.arange(tp,device=packet.device,dtype=torch.int64)[None,:,None]*stride
    valid=(ids>=starts)&(ids<starts+stride)&(ids<vocab)&torch.isfinite(values)
    pad=(ids==vocab)&torch.isneginf(values)
    # The sender sorts original IDs and pads with vocab. IDs must be unique.
    order=(ids[:,:,1:]>ids[:,:,:-1])|((ids[:,:,1:]==vocab)&(ids[:,:,:-1]==vocab))
    good=(p[:,:,0]==1).all()&(valid|pad).all()&order.all()&(valid.sum(2)>=k).all()
    if not bool(good.item()):
        return None
    ids=ids.reshape(rows,tp*wire_cap).contiguous()
    values=values.reshape(rows,tp*wire_cap).contiguous()
    dense=torch.full((rows,vocab),-torch.inf,device=packet.device,dtype=dtype)
    if dense.is_cuda:
        # Reuse the tested masked scatter; no padded slot may overwrite a real ID.
        import triton as tr
        from lighthead.sampling.kernels import scatter
        scatter[(tr.cdiv(ids.shape[1],128),rows)](ids,values,dense,vocab,ids.shape[1],128,num_warps=4)
    else:
        real=ids<vocab
        r=torch.arange(rows,device=packet.device)[:,None].expand_as(ids)
        dense[r[real],ids[real]]=values[real]
    return dense


def qualify_distributed_padding_sampling(paths, stock, full_projection, gather, agree,
                                          vocab, stride, tp, k, *, padding=False, verifiers=None, compact_dispatch=None):
    """Qualify actual-M local support and global filter, with collective votes."""
    import torch
    from lighthead.native.lt_backend.spec_sampling import topk_equivalent,validate_sampling_projection
    def probe(rows,path):
        dev=path.x.device
        gen=torch.Generator(device=dev).manual_seed(27139+rows)
        qualified_packet=False
        qualified_compact=False
        for scale in (.125,1.):
            real=torch.randn((rows,path.d),device=dev,dtype=path.x.dtype,generator=gen)*scale
            stage_speculative_input(path.x,real)
            if hasattr(path,"spec_actual_m"):path.spec_actual_m.fill_(rows)
            local=stock(real)[:,:path.n].contiguous()
            padded=stock(path.x)[:rows,:path.n].contiguous()
            reference=full_projection(real)
            full_padded=full_projection(path.x)[:rows].contiguous()
            local_ok=topk_equivalent(local,padded,k)
            full_ok=topk_equivalent(reference,full_padded,k)
            if agree(local_ok and full_ok,dev)!=tp:return False
            path.graph.replay()
            packet=gather(path.y[:rows],dim=-1)
            merged=merge_candidates(packet,vocab,stride,tp,k,path.spec_wire_cap,dtype=path.x.dtype)
            # A common fallback is safe; a successful packet must preserve the
            # actual-M native support and installed filter on every rank.
            ok=merged is None or validate_sampling_projection(reference,merged,k,support_only=True)
            if agree(ok,dev)!=tp:return False
            if merged is not None:qualified_packet=True
            if verifiers is not None and path.m in verifiers and compact_dispatch is not None and rows in compact_dispatch:
                verifier=verifiers[path.m]
                # A rejected local packet is already a safe Stock route;
                # it is not evidence against the compact sampler itself.
                if merged is not None:
                    try:
                        ready=verifier.qualify(packet,reference)
                        issue=verifier.qualification_issue
                    except Exception as exc:
                        ready=False;issue=str(exc)
                    if agree(ready,dev)!=tp:
                        print(f"[LightHead] TP2 speculative compact padding M={rows} Q={path.m} unavailable: {issue}",flush=True)
                        compact_dispatch.discard(rows)
                    else:qualified_compact=True
        if not qualified_packet:
            if compact_dispatch is not None:compact_dispatch.discard(rows)
            return False
        if compact_dispatch is not None and not qualified_compact:compact_dispatch.discard(rows)
        return True
    plan=qualify_speculative_dispatch(paths,padding=padding,probe=probe)
    if padding:
        for path in paths.values():
            path.stats.zero_()
            if getattr(path,'packet_trace',None) is not None:path.packet_trace.zero_()
            if hasattr(path,"spec_actual_m"):path.spec_actual_m.fill_(path.m)
    return plan


class DistributedCompactOutput(NamedTuple):
    verifier: object
    rows: int
    packet: object
    device_fallback: object=None
    status: int|None=None
    profile_probe: object=None


class DistributedStochasticProjection:
    def __init__(self,paths,scratch,counts,gather,vocab,padded_shard,tp,speculator,k,*,dispatch=None,verifiers=None,compact_dispatch=None,timing=False,device_fallbacks=None,device_stats=None):
        self.paths=paths;self.scratch=scratch;self.counts=counts;self.gather=gather
        self.vocab=vocab;self.padded_shard=padded_shard;self.tp=tp;self.speculator=speculator
        self.sampling_k=k
        self.verifiers=verifiers or {}
        self.compact_dispatch=set(compact_dispatch or ())
        self.timing=timing
        import os
        self.diagnostics=timing or os.getenv('LIGHTHEAD_TP2_SPEC_DIAGNOSTICS')=='1'
        self.dispatch=dispatch_shapes(paths) if dispatch is None else dispatch
        from .speculative_diagnostics import SpecProjectionDiagnostics
        self.spec_diag=SpecProjectionDiagnostics(counts,tp)
        self.device_fallbacks=device_fallbacks or {}
        self.device_stats=device_stats
        self.device_event=None
        self.device_stream=None
        self.device_profile=None
        if os.getenv('LIGHTHEAD_TP2_SPEC_DEVICE_PROFILE')=='1' and os.getenv('LIGHTHEAD_SPEC_TARGET_SHADOW')=='1':
            from .speculative_profile import SpecDeviceProfile
            self.device_profile=SpecDeviceProfile(os.getenv('LIGHTHEAD_TP2_SPEC_DEVICE_PROFILE_EVERY','8'))

    def mark_stream(self,device):
        if not self.device_fallbacks:return
        import torch
        stream=torch.cuda.current_stream(device)
        if self.device_event is None:self.device_event=torch.cuda.Event()
        self.device_event.record(stream);self.device_stream=stream

    def project(self,hidden_states,*,rows=None,runner=None,batch=None,device=False):
        import torch
        rows=hidden_states.shape[0] if rows is None else rows
        path=self.paths[self.dispatch[rows]]
        self.spec_diag.poll()
        if self.device_event is not None:
            stream=torch.cuda.current_stream(path.x.device)
            if stream!=self.device_stream:stream.wait_event(self.device_event)
        sample_timing=self.timing and path.rank==0 and self.counts['spec_sampling_attempted_steps']%32==0
        if sample_timing:
            events=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
            events[0].record()
        probe=self.device_profile.maybe(path,rows) if device and self.device_profile is not None else None
        replayed=False
        if (hidden_states is not None and getattr(self.speculator,'draft_logits',None) is None and
                hidden_states.shape[1:]==path.x.shape[1:] and 0<rows<=path.m and
                hidden_states.dtype==path.x.dtype and hidden_states.device==path.x.device and
                (self.scratch is None or self.scratch.admits(torch.cuda.current_stream(path.x.device)))):
            if hasattr(path,"spec_actual_m"):path.spec_actual_m.fill_(rows)
            if getattr(path,'global_threshold',False):path.force.zero_()
            replayed=True
            if rows==path.m:packet=path.run(hidden_states)
            else:
                stage_speculative_input(path.x,hidden_states)
                path.graph.replay();packet=path.y[:rows]
        else:
            if device:raise RuntimeError("TP2 spec device fallback: local tensor/workspace contract violated")
            # With global cutoff the local graph contains an unconditional
            # NCCL MAX *before* its packet gather. On a local bypass replay
            # it with force set, zero effective screen rows and a sentinel.
            # Both ranks enter the exact same collective sequence.
            if getattr(path,'global_threshold',False):
                path.force.fill_(True);path.spec_actual_m.fill_(rows)
                path.graph.replay();packet=path.y[:rows]
            else:
                packet=path.x.new_full((rows,path.spec_wire_cap+1),-1,dtype=torch.int64)
        self.counts['spec_sampling_attempted_steps']+=1
        self.counts['spec_sampling_attempted_rows']+=rows
        if getattr(path,'global_threshold',False):
            c=self.counts;c['spec_global_steps']+=1;c['spec_global_rows']+=rows
            if path.rank==0 and (c['spec_global_steps']==1 or c['spec_global_steps']%128==0):
                print(f'[LightHead] TP2 speculative global cutoff replay M={rows} Q={path.m} steps={c["spec_global_steps"]}/{c["spec_sampling_attempted_steps"]} rows={c["spec_global_rows"]}/{c["spec_sampling_attempted_rows"]}',flush=True)
        base=f'spec_sampling_m{rows}_'
        self.counts[base+'attempted_rows']+=rows
        if not replayed:self.counts[base+'local_replay_skipped_rows']+=rows
        if sample_timing:events[1].record()
        if probe:probe.mark('local')
        gathered=self.gather(packet,dim=-1)
        if sample_timing:events[2].record()
        if probe:probe.mark('gather')
        verifier=self.verifiers.get(path.m) if rows in self.compact_dispatch else None
        if device:
            if verifier is None or runner is None:
                raise RuntimeError("TP2 spec device fallback: missing qualified verifier")
            recovery=self.device_fallbacks[rows]
            verifier.replay(gathered,runner,batch,wait=False)
            if probe:probe.mark('verify')
            import os
            shadow=os.getenv('LIGHTHEAD_SPEC_TARGET_SHADOW')=='1'
            c=self.counts;step=c['spec_device_steps']
            forced_full=shadow and step%64==0
            forced_packet=shadow and not forced_full and (not c['spec_device_shadow_forced_packet'] or step%64==32)
            if forced_full:verifier.read[0].zero_()
            elif forced_packet:
                flag=verifier.read[0]
                flag.copy_(torch.where(flag==1,2,flag))
            recovery.replay()
            if probe:probe.mark('recovery')
            c['spec_device_steps']+=1;c['spec_device_rows']+=rows
            if path.rank==0 and c['spec_device_steps']==1:
                print(f'[LightHead] TP2 speculative target_sampling replay M={path.m}; device-only',flush=True)
            if path.rank==0 and (c['spec_device_steps']==1 or c['spec_device_steps']%128==0):
                print(f'[LightHead] TP2 spec device fallback replay M={rows} Q={path.m}; no CPU decision readback steps={c["spec_device_steps"]}/{c["spec_sampling_attempted_steps"]} rows={c["spec_device_rows"]}/{c["spec_sampling_attempted_rows"]}',flush=True)
                def report_device(v):
                    print(f'[LightHead] TP2 spec device stats steps={v[0]} rows={v[1]} compact={v[2]} sampler_rescue={v[3]} native_packet={v[4]} full_head={v[5]}',flush=True)
                self.spec_diag.submit(self.device_stats,report_device)
            status=None
            if shadow:
                status,direct,rescue=map(int,verifier.read.tolist())
                c['spec_device_shadow_steps']+=1
                c['spec_device_shadow_rows']+=rows
                c['spec_device_shadow_forced_full']+=int(forced_full and status==0)
                c['spec_device_shadow_forced_packet']+=int(forced_packet and status==2)
                if status==1:
                    c['spec_sampling_compact_rows']+=direct
                    c['spec_sampling_sampler_rescue_rows']+=rescue
                elif status==2:c['spec_sampling_native_rows']+=rows
                else:c['spec_sampling_fallback_rows']+=rows
                if path.rank==0 and (step==0 or forced_full or forced_packet or step%32==31):
                    print(f'[LightHead] TP2 spec device shadow steps={c["spec_device_shadow_steps"]} rows={c["spec_device_shadow_rows"]} forced_full={c["spec_device_shadow_forced_full"]} forced_packet={c["spec_device_shadow_forced_packet"]}',flush=True)
            self.spec_diag.local(path,rows,c['spec_device_steps'])
            if probe:probe.status=status;probe.forced=forced_full or forced_packet
            return DistributedCompactOutput(verifier,rows,gathered,recovery,status,probe)
        status=2
        if verifier is not None and hidden_states is not None and runner is not None:
            status,direct,rescue=verifier.replay(gathered,runner,batch)
        if status==1:
            merged=DistributedCompactOutput(verifier,rows,gathered)
            self.counts['spec_sampling_compact_rows']+=direct
            self.counts['spec_sampling_sampler_rescue_rows']+=rescue
            self.counts[base+'compact_rows']+=direct
            self.counts[base+'sampler_rescue_rows']+=rescue
        else:
            # Independent validation of byte-identical sharded packets.
            # A compact verifier failure cannot justify stock if the
            # gathered packet still certifies complete local top-k support.
            merged=merge_candidates(gathered,self.vocab,self.padded_shard,self.tp,
                                    self.sampling_k,path.spec_wire_cap,dtype=path.x.dtype)
            if status==0:self.counts[base+'compact_rejected_rows']+=rows
            if status==2:self.counts[base+'compact_native_rows']+=rows
            if merged is not None:
                self.counts['spec_sampling_native_rows']+=rows
                self.counts[base+'native_packet_rows']+=rows
                if status==0:self.counts[base+'compact_rejected_valid_packet_rows']+=rows
        if sample_timing:
            events[3].record()
            self.spec_diag.timing(path,rows,events,status,replayed)
        if merged is None:
            self.counts['spec_sampling_fallback_steps']+=1
            self.counts['spec_sampling_fallback_rows']+=rows
            self.counts[base+'stock_rows']+=rows
            # Diagnostic synchronization is deliberately sampled unless
            # explicitly requested. Do not add a GPU wait on every fallback.
            first_shape=self.counts[base+'stock_rows']==rows
            if self.diagnostics or first_shape or self.counts['spec_sampling_attempted_steps']%64==0:
                self.spec_diag.fallback(path,rows,gathered,status,replayed,first_shape=first_shape)
            if self.counts['spec_sampling_fallback_steps']==1 and path.rank==0:
                print(f'[LightHead] TP{self.tp} speculative target_sampling collective fallback M={path.m}',flush=True)
            self.report(path,rows)
            return None
        self.counts['spec_sampling_accelerated_steps']+=1
        self.counts['spec_sampling_accelerated_rows']+=rows
        steps=self.counts['spec_sampling_accelerated_steps']
        if rows!=path.m:
            self.counts[f'spec_sampling_padded_m{rows}_q{path.m}']+=1
        if path.rank==0 and steps==1:
            print(f'[LightHead] TP{self.tp} speculative target_sampling accelerated M={path.m}; '
                  f'rows={self.counts["spec_sampling_accelerated_rows"]}/'
                  f'{self.counts["spec_sampling_attempted_rows"]}',flush=True)
        self.report(path,rows)
        return merged

    def report(self,path,rows):
        c=self.counts;steps=c['spec_sampling_attempted_steps']
        if path.rank==0 and (steps==1 or steps%64==0):
            print(f'[LightHead] TP{self.tp} spec routes M={rows} steps={steps} attempted={c["spec_sampling_attempted_rows"]} '
                  f'compact={c["spec_sampling_compact_rows"]} sampler_rescue={c["spec_sampling_sampler_rescue_rows"]} '
                  f'native_packet={c["spec_sampling_native_rows"]} stock={c["spec_sampling_fallback_rows"]}',flush=True)
            base=f'spec_sampling_m{rows}_'
            print(f'[LightHead] TP{self.tp} spec packet M={rows} Q={path.m} path={type(path).__name__} '
                  f'attempted={c[base+"attempted_rows"]} stock={c[base+"stock_rows"]} '
                  f'diagnostic_stock_rows={c[base+"diagnostic_stock_rows"]} sampled_invalid_sender_rows={c[base+"invalid_sender_rows"]} '
                  f'compact_rejected={c[base+"compact_rejected_rows"]} '
                  f'compact_rejected_valid={c[base+"compact_rejected_valid_packet_rows"]} '
                  f'sampled_malformed={c[base+"malformed_payload_rows"]}',flush=True)
        self.spec_diag.local(path,rows,steps)
