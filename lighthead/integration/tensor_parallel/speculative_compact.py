"""Graph-replayed compact stochastic verifier after a TP vocabulary all-gather.

Only complete sharded head packets are admitted. Native RNG and prefix
assembly are shared with TP1. Uncertain sampler rows use the installed native
filter/rejection on the original vocabulary layout; good rows stay compact.
If the head packet itself is incomplete, all ranks use the original runner.
"""
import torch
import triton as tr
import triton.language as tl
from lighthead.integration.graph_runtime.lifecycle import warmup_stream,eager_branch,capture_branches
from lighthead.integration.vllm.compact_verifier import compact_verify
from lighthead.native.lt_backend.spec_compact_path import (
    stage_extra,native_topk_tie_policy,native_row_results,_scatter_results)
from lighthead.native.lt_backend.spec_sampling import stage_sampling
from lighthead.sampling.sampler_kernels import certify_rows
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature


@tr.jit
def _decode(Packet,Keys,Raw,Head,Actual,K,T,
            N:tl.constexpr,STRIDE:tl.constexpr,W:tl.constexpr,TP:tl.constexpr,
            MAXK:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0);real=tl.load(Actual)
    j=tl.arange(0,B)
    rk=j//W;slot=j%W
    live=j<TP*W
    base=row*TP*(W+1)+rk*(W+1)
    p=tl.load(Packet+base+slot+1,live,-1)
    status=tl.load(Packet+base,live,0)
    key=p>>16
    z=(p&65535).to(tl.int16).to(Raw.dtype.element_ty,bitcast=True)
    v=(key>=rk*STRIDE)&(key<(rk+1)*STRIDE)&(key<N)&(tl.abs(z.to(tl.float32))<float('inf'))
    pad=(key==N)&(z==-float('inf'))
    # Each sender sorts by original IDs and pads after the valid IDs.
    prev=tl.load(Packet+base+slot,live&(slot>0),0)>>16
    ordered=(slot==0)|(key>prev)|((key==N)&(prev==N))
    ok=tl.sum((live&((status!=1)|~(v|pad)|~ordered)).to(tl.int32),0)==0
    for r in tl.static_range(TP):
        ok &= tl.sum((live&(rk==r)&v).to(tl.int32),0)>=MAXK
    # Head validity must depend only on the identical gathered bytes;
    # request-specific sampler eligibility is checked separately below.
    active=row<real
    tl.store(Head+row,ok&active)
    tl.store(Keys+row*TP*W+j,tl.where(v&active,key,N).to(tl.int32),live)
    tl.store(Raw+row*TP*W+j,tl.where(v&active,z,-float('inf')),live)


@tr.jit
def _filtered(Keys,Scaled,Good,Kth,Pth,Tie,Out,N:tl.constexpr,C:tl.constexpr,B:tl.constexpr):
    r=tl.program_id(0);j=tl.arange(0,B)
    key=tl.load(Keys+r*C+j,j<C,N)
    z=tl.load(Scaled+r*C+j,j<C,-float('inf'))
    k=tl.load(Kth+r);p=tl.load(Pth+r);tie=tl.load(Tie+r)
    live=(j<C)&(key>=0)&(key<N)&(tl.abs(z)<float('inf'))
    keep=live&tl.load(Good+r)&(z>=p)&((z>k)|((z==k)&(key<=tie)))
    tl.store(Out+r*C+j,tl.where(keep,z,-float('inf')),j<C)


@tr.jit
def _plan(Head,Certain,Actual,Rows,Count,Flags,Read,M:tl.constexpr,QS:tl.constexpr,B:tl.constexpr):
    i=tl.arange(0,B);active=i<tl.load(Actual)
    head=tl.load(Head+i,i<M,False)
    direct=tl.load(Certain+i,i<M,False)&head&active
    bad=tl.sum((active&~head).to(tl.int32),0)
    pending=active&head&~direct
    count=tl.sum(pending.to(tl.int32),0)
    take=(bad==0)&(count>0)&(count<=QS[-1])
    order=tl.sort(tl.where(pending,i,M),descending=False)
    tl.store(Rows+i,tl.where(take&(order<M),order,0).to(tl.int64),i<QS[-1])
    tl.store(Count,count)
    selected=tl.full((),False,tl.int1)
    for j in tl.static_range(len(QS)):
        use=take&~selected&(count<=QS[j])
        tl.store(Flags+j,use)
        selected |= use
    # 0: invalid/ineligible head; 1: all rows resolved; 2: native sampler
    # with valid sparse logits (large uncertain group). One host readback.
    tl.store(Read,tl.where(bad>0,0,tl.where((count==0)|take,1,2)))
    tl.store(Read+1,tl.sum(direct.to(tl.int32),0))
    tl.store(Read+2,tl.where(take,count,0))


@tr.jit
def _native_packet_plan(Head,Actual,Read,M:tl.constexpr,B:tl.constexpr):
    # No compact sampling result is consumed in this graph. A valid packet
    # enters the separately qualified device-native sampler; an invalid one
    # enters the actual-M replicated full head.
    i=tl.arange(0,B)
    bad=tl.sum(((i<tl.load(Actual))&~tl.load(Head+i,i<M,False)).to(tl.int32),0)
    tl.store(Read,tl.where(bad==0,2,0))
    tl.store(Read+1,0);tl.store(Read+2,0)


class PacketVerifier:
    def __init__(self,m,vocab,stride,tp,k,w,device,fp64,*,dtype=torch.float16,conservative_ties=False,native_packet_only=False):
        self.native_packet_only=bool(native_packet_only)
        if dtype not in (torch.float16,torch.bfloat16):raise ValueError("native 16-bit wire dtype required")
        self.m=m;self.n=vocab;self.stride=stride;self.tp=tp;self.spec_max_k=k
        self.w=w;self.c=tp*w;self.fp64=fp64;self.device=device
        # Retain Q4 for the common case; larger batches need a bounded
        # overflow bucket rather than discarding every certified row.
        self.rescue_sizes=(min(m,4),) if m<32 else (4,8,16,32)
        self.q=self.rescue_sizes[-1]
        self.qualification_issue=None
        dev=device;c=self.c
        def tensor(shape,dtype,value):return torch.full(shape,value,device=dev,dtype=dtype)
        self.packet=tensor((m,tp*(w+1)),torch.int64,0)
        self.spec_actual_m=tensor((),torch.int32,m)
        self.spec_k=tensor((m,),torch.int32,k);self.spec_p=tensor((m,),torch.float32,.95)
        self.spec_temperature=tensor((m,),torch.float32,.6)
        self.spec_next_draft=tensor((m,),torch.int64,-1)
        self.spec_positions=torch.arange(m,device=dev,dtype=torch.int64)+19
        self.spec_seeds=torch.arange(m,device=dev,dtype=torch.int64)*12701+13
        self.mapping=torch.arange(m,device=dev,dtype=torch.int32)
        self.keys=tensor((m,c),torch.int32,vocab);self.raw=tensor((m,c),dtype,-torch.inf)
        self.scaled=tensor((m,c),torch.float32,-torch.inf);self.filtered=torch.empty_like(self.scaled)
        self.head=tensor((m,),torch.bool,False);self.good=torch.empty_like(self.head)
        self.reason=tensor((m,),torch.int32,0)
        self.kth=tensor((m,),torch.float32,0.);self.pth=torch.empty_like(self.kth)
        self.tie=tensor((m,),torch.int32,vocab);self.force=tensor((),torch.bool,False)
        self.spec_accept=tensor((m,),torch.bool,False)
        self.spec_token=tensor((m,),torch.int64,-1)
        self.certain=tensor((m,),torch.bool,False)
        self.force_rescue=tensor((m,),torch.bool,False)
        self.rescue_flags=tensor((len(self.rescue_sizes),),torch.bool,False)
        self.rescue_rows=tensor((self.q,),torch.int64,0)
        self.rescue_count=tensor((),torch.int32,0)
        self.read=tensor((3,),torch.int32,0)
        self.spec_filter_buffers={}
        self.tie_policy=2 if conservative_ties else native_topk_tie_policy(vocab,str(dev))
        with warmup_stream(dev) as side:self.execute(eager_branch)
        self.graph=torch.cuda.CUDAGraph()
        with capture_branches(self.graph) as if_body:self.execute(if_body)

    def execute(self,if_body):
        m,c,w=self.m,self.c,self.w;dev=self.device
        _decode[(m,)](self.packet,self.keys,self.raw,self.head,self.spec_actual_m,self.spec_k,
            self.spec_temperature,self.n,self.stride,w,self.tp,self.spec_max_k,tr.next_power_of_2(c),num_warps=4)
        if self.native_packet_only:
            self.certain.zero_()
            _native_packet_plan[(1,)](self.head,self.spec_actual_m,self.read,m,tr.next_power_of_2(m),num_warps=1)
            return
        self.scaled.copy_(self.raw)
        apply_temperature(self.scaled,self.mapping,self.spec_temperature)
        # Distinct binary16 values preserve strict order under bounded
        # FP32 temperature scaling. Unusual parameters go to native filtering,
        # never a rank-local decision to enter the distributed full head.
        eligible=(self.head&(self.spec_k>=1)&(self.spec_k<=self.spec_max_k)&
                  (self.spec_temperature>=2.**-20)&(self.spec_temperature<=2.**20))
        certify_rows[(m,)](self.scaled,self.keys,eligible,self.force,self.pth,self.good,self.reason,
            c,self.n,self.spec_max_k,1.,0.,tr.next_power_of_2(c),self.spec_k,self.spec_p,True,
            ROW_HEAD=True,TopKThreshold=self.kth,TOPK_TIE_POLICY=self.tie_policy,TopKTieLimit=self.tie,
            num_warps=4,enable_fp_fusion=False)
        _filtered[(m,)](self.keys,self.scaled,self.good,self.kth,self.pth,self.tie,self.filtered,
            self.n,c,tr.next_power_of_2(c),num_warps=4)
        self.certain.zero_()
        compact_verify(self.keys,self.filtered,self.spec_next_draft,self.spec_seeds,self.spec_positions,
            self.spec_temperature,self.good,self.n,self.fp64,out=(self.spec_accept,self.spec_token,self.certain))
        self.certain.logical_and_(~self.force_rescue)
        _plan[(1,)](self.head,self.certain,self.spec_actual_m,self.rescue_rows,
            self.rescue_count,self.rescue_flags,self.read,
            m,self.rescue_sizes,tr.next_power_of_2(m),num_warps=1)
        for j,capacity in enumerate(self.rescue_sizes):
            rows=self.rescue_rows[:capacity]
            small=self.rescue_flags[j]
            def rescue(rows=rows,small=small,capacity=capacity):
                # Exactly one bucket runs. A larger bucket never adds work
                # to a Q4 rescue other than its conditional node.
                dense=self.materialize_rows(rows)
                live=(torch.arange(capacity,device=dev)<self.rescue_count)&small
                dense[:,0].masked_fill_(~live,0.)
                a,t=native_row_results(dense,self.spec_k[rows],self.spec_p[rows],
                    self.spec_temperature[rows],self.spec_next_draft[rows],self.spec_seeds[rows],
                    self.spec_positions[rows],self.fp64,owner=self)
                _scatter_results[(1,)](rows,self.rescue_count,small,a,t,self.spec_accept,self.spec_token,
                    capacity,tr.next_power_of_2(capacity),num_warps=1)
            if_body(small,rescue)

    def materialize_rows(self,rows=None,filtered=False):
        from lighthead.sampling.kernels import scatter
        keys=self.keys if rows is None else self.keys.index_select(0,rows)
        raw=self.filtered if filtered else self.raw
        raw=raw if rows is None else raw.index_select(0,rows)
        dense=torch.full((raw.shape[0],self.n),-torch.inf,device=self.device,dtype=raw.dtype)
        scatter[(tr.cdiv(self.c,128),raw.shape[0])](keys,raw,dense,self.n,self.c,128,num_warps=4)
        return dense

    def stage_packet(self,packet):
        from lighthead.integration.vllm.speculative import stage_speculative_input
        stage_speculative_input(self.packet,packet)

    def stage_metadata(self,runner,batch,rows):
        from lighthead.integration.vllm.spec_sampling import get_compact_metadata
        draft,pos,local,seeds=get_compact_metadata(runner,batch)
        st=runner.sampler.sampling_states
        stage_sampling(self,rows,batch.expanded_idx_mapping,st.top_k.gpu,st.top_p.gpu,st.temperature.gpu)
        stage_extra(self,rows,batch.expanded_idx_mapping,draft,pos,local,seeds)

    def replay(self,packet,runner,batch,*,wait=True):
        self.stage_packet(packet);self.stage_metadata(runner,batch,packet.shape[0])
        self.graph.replay()
        return tuple(self.read.tolist()) if wait else None

    def qualify(self,packet,reference,*,allow_packet_fallback=False):
        """Compare actual compact filtered values and native row outputs.

        Test nominal and forced sampler-rescue routes on identical metadata.
        No acceptance of a shape solely because it fell back.
        """
        from lighthead.native.lt_backend.spec_compact_path import filter_dense
        self.qualification_issue=None
        if reference.dtype!=self.raw.dtype:
            self.qualification_issue="wire/reference dtype mismatch";return False
        self.spec_actual_m.fill_(packet.shape[0])
        self.stage_packet(packet)
        rows=packet.shape[0]
        self.spec_next_draft[:rows].copy_(reference.argmax(1))
        self.spec_next_draft[::2].fill_(-1)
        raw_ref=reference.contiguous()
        k,p,temp=(t[:rows] for t in (self.spec_k,self.spec_p,self.spec_temperature))
        expected=filter_dense(raw_ref,k,p,temp)
        a,t=native_row_results(raw_ref,k,p,temp,self.spec_next_draft[:rows],
            self.spec_seeds[:rows],self.spec_positions[:rows],self.fp64)
        # Independent real-packet filter comparison is also mandatory for
        # status=2: no compact output is consumed, but the native sampler must
        # see the same full-vocabulary distribution. Shape/device recovery is
        # separately qualified before enabling this route at runtime.
        passed=False
        try:
            for forced in (False,True):
                self.force_rescue.zero_()
                if forced:self.force_rescue[:1].fill_(True)
                self.graph.replay()
                status,direct,rescued=map(int,self.read.tolist())
                if status==2 and (allow_packet_fallback or self.native_packet_only):
                    if not bool(self.head[:rows].all().item()):
                        self.qualification_issue="native packet route has invalid head"
                        return False
                    native=filter_dense(self.materialize_rows()[:rows],k,p,temp)
                    if not torch.equal(native,expected):
                        self.qualification_issue=f"native packet filtered support/values mismatch forced={forced}"
                        return False
                    if self.native_packet_only:
                        if direct or rescued:
                            self.qualification_issue="native-only verifier emitted compact results"
                            return False
                    continue
                if status!=1:
                    self.qualification_issue=(f"status={status} direct={direct}/{rows} "
                        f"pending={int(self.rescue_count.item())} max_rescue={self.q} forced={forced}")
                    return False
                if not torch.equal(a,self.spec_accept[:rows]):
                    self.qualification_issue=f"accept/reject mismatch forced={forced}"
                    return False
                if not torch.equal(t[~a],self.spec_token[:rows][~a]):
                    self.qualification_issue=f"correction token mismatch forced={forced}"
                    return False
                # Check actual compact filtering for direct rows and the
                # installed full-width filter for candidate-only rescue.
                native=filter_dense(self.materialize_rows()[:rows],k,p,temp)
                own=self.materialize_rows(filtered=True)[:rows]
                own=torch.where(self.certain[:rows,None],own,native)
                if not torch.equal(own,expected):
                    self.qualification_issue=f"filtered support/values mismatch forced={forced}"
                    return False
                if self.native_packet_only:
                    self.qualification_issue="native-only verifier did not select native packet"
                    return False
                if not forced:passed=direct>0
                else:passed=passed and rescued>0
            if allow_packet_fallback or self.native_packet_only:
                # The caller additionally requires a deterministic direct and
                # forced-rescue probe for any compact-capable graph.
                return True
            if not passed:self.qualification_issue="no observed direct or forced rescue evidence"
            return passed
        finally:self.force_rescue.zero_()

    def qualify_direct_probe(self):
        """Ensure direct and forced rescue actually execute on known logits.

        Real BF16 weight probes may have split cutoff ties or uncertain
        top-p boundaries in every row. That is a valid native recovery
        decision, not evidence of an incorrect compact implementation.
        """
        if self.native_packet_only:return True
        from .speculative_sampling import pack_candidates
        m,k,n,w,stride=self.m,self.spec_max_k,self.n,self.w,self.stride
        if min(stride,n-stride)<k or w<k:return False
        dev=self.device;dtype=self.raw.dtype
        reference=torch.full((m,n),-32.,device=dev,dtype=dtype)
        keys=torch.arange(k,device=dev,dtype=torch.int32).expand(m,-1).contiguous()
        # Exactly representable increments; no split top-k tie. Spread
        # probability enough that a native correction can be exercised.
        values=torch.arange(k,device=dev,dtype=torch.float32)*.5
        flag=torch.ones((),device=dev,dtype=torch.int32)
        packets=[]
        for rank in range(self.tp):
            start=rank*stride
            ref=(values+rank*.125).to(dtype).expand(m,-1).contiguous()
            reference[:,start:start+k].copy_(ref)
            # pack_candidates expects >=wire_cap storage slots.
            ids=torch.full((m,w),min(stride,n-start),device=dev,dtype=torch.int32)
            vals=torch.full((m,w),-float('inf'),device=dev,dtype=torch.float32)
            ids[:,:k].copy_(keys);vals[:,:k].copy_(ref)
            packets.append(pack_candidates(ids,vals,flag,min(stride,n-start),start,n,k,w,dtype=dtype))
        return self.qualify(torch.cat(packets,1),reference)
