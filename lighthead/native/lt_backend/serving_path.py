"""Serving-only dynamic sampling path with GPU-local full native 16-bit fallback.
The fixed reference graph is unchanged. No host predicate on TP1 replay.
"""
from .path import *
from .row_fallback import execute_rowwise_target
from lighthead.integration.vllm.greedy_target import stock_target_tokens

@tr.jit
def candidate_argmax(Keys, Values, Targets, Tokens, Bad, N:tl.constexpr,
                     CAP:tl.constexpr, BLOCK:tl.constexpr, MAPPED_DRAFT:tl.constexpr):
    row = tl.program_id(0)
    column = tl.arange(0, BLOCK)
    source = tl.load(Keys + row * CAP + column, column < CAP, N)
    valid = (source >= 0) & (source < N)
    value = tl.load(Values + row * CAP + column, valid, -float("inf")).to(tl.float32)
    if MAPPED_DRAFT:
        target = tl.load(Targets + source, valid, 2147483647)
    else:
        target = source
    maximum = tl.max(value, 0)
    # The stock sampler resolves a tie in target-vocabulary order.
    winner = tl.min(tl.where(valid & (value == maximum), target, 2147483647), 0)
    if winner == 2147483647:
        tl.atomic_or(Bad, 1, sem="relaxed")
    if MAPPED_DRAFT:
        tl.store(Tokens + row, winner)
    else:
        # A finite certified winner is common to verification, bonus, and
        # ordinary greedy sampling. Their NaN semantics only differ on fallback.
        tl.store(Tokens + row * 3, winner)
        tl.store(Tokens + row * 3 + 1, winner)
        tl.store(Tokens + row * 3 + 2, winner)


@tr.jit
def count_greedy_route(Route,Counts):
    route=tl.load(Route)
    tl.atomic_add(Counts+route,1,sem='relaxed')


class DynamicServingPath(DynamicCapacityPath):
    def __init__(self,head,x,caps,seed_count,policy,layout,p,temp,fp64=False,graph=True,enabled=None,dynamic=True,greedy_logits=False, draft_targets=None, stock_draft_tokens=None, greedy_target=False, row_fallback=False, padding=False, compact_memory=False, skip_padding_rows=False,query_rescue=False,direct_fused=False,greedy_direct=False,greedy_seed_mode="native",spec_sampling=False,spec_rowwise=False,spec_rescue_q=0,spec_rescue_qs=(),spec_tiled_seed=False,spec_tile_max_seed=False,spec_tile_max_per_tile=1,spec_prune_native_union=False,spec_compact=False,spec_direct=False,spec_direct_mode="qualified",spec_timing=False,spec_candidate_rescue=True,draft_rescue_q=0,direct_exact=False,direct_token=False,direct_rescue_caps=(),ordinary_timing=False):
        if not dynamic:raise ValueError("dynamic serving only")
        if getattr(head,'softcap',None) is not None and greedy_logits:
            raise ValueError('softcap speculative path is not qualified')
        self.policy=policy;self.layout=layout;self.dynamic=True
        if enabled is not None and not set(enabled).issubset(caps):raise ValueError('unknown enabled capacity')
        self.active_caps=sorted(set(caps if enabled is None else enabled))
        if not self.active_caps:raise ValueError('no enabled capacity')
        self.direct_fused=bool(direct_fused)
        self.direct_token=bool(direct_token)
        self.direct_exact=bool(direct_exact or direct_token)
        self.direct_rescue_caps=tuple(direct_rescue_caps or (max(self.active_caps),))
        if (self.direct_rescue_caps!=tuple(sorted(set(self.direct_rescue_caps)))
                or self.direct_rescue_caps[-1]!=max(self.active_caps)
                or not set(self.direct_rescue_caps)<=set(caps)
                or (len(self.direct_rescue_caps)>1 and not self.direct_token)):
            raise ValueError('direct rescue requires sorted freshly qualified capacities ending at final cap')
        self.ordinary_timing=None
        if ordinary_timing and self.direct_exact:
            from lighthead.integration.vllm.ordinary_timing import OrdinaryGraphTiming
            self.ordinary_timing=OrdinaryGraphTiming(head_detail=True,
                fused_screen=getattr(head,'split_mode','split')!='split')
        if self.direct_exact and (greedy_logits or self.direct_fused or len(self.active_caps)!=1 or policy!='qualified' or x.dtype!=torch.float16 or getattr(head,'softcap',None) is not None):
            raise ValueError('exact direct requires one qualified FP16 ordinary capacity without softcap')
        if self.direct_fused and (len(self.active_caps)!=1 or policy!='qualified' or x.dtype!=torch.float16 or greedy_logits):
            raise ValueError('TP1 direct fused requires a fixed-capacity qualified FP16 sampling path')
        self.capmax=max(self.active_caps);m=x.shape[0];n=head.n;dev=x.device
        self.legacy=True;self.head_only=False
        self.greedy_logits = greedy_logits
        self.spec_sampling=bool(spec_sampling)
        if self.spec_sampling and (not greedy_logits or greedy_target or draft_targets is not None):
            raise ValueError('stochastic verification requires candidate logits output')
        self.spec_rowwise=bool(self.spec_sampling and spec_rowwise and m>1)
        self.spec_rescue_q=int(spec_rescue_q) if self.spec_rowwise else 0
        from .dense_rescue_policy import rescue_buckets
        self.spec_rescue_qs=rescue_buckets(self.spec_rescue_q,
            spec_rescue_qs if self.spec_rowwise else (),m)
        self.spec_tiled_seed=bool(spec_tiled_seed and self.spec_rowwise and x.dtype==torch.float16)
        self.spec_tile_max_seed=bool(spec_tile_max_seed and self.spec_rowwise and x.dtype==torch.float16)
        self.spec_tile_max_per_tile=int(spec_tile_max_per_tile) if self.spec_tile_max_seed else 0
        if self.spec_tile_max_seed and self.spec_tile_max_per_tile not in (1,2,4):raise ValueError('invalid tile-max winner count')
        if self.spec_tiled_seed and self.spec_tile_max_seed:raise ValueError('conflicting seed selectors')
        self.spec_compact=bool(spec_compact and self.spec_rowwise)
        self.spec_candidate_rescue=bool(spec_candidate_rescue and self.spec_compact)
        self.spec_direct=bool(spec_direct and self.spec_compact and x.dtype==torch.float16)
        self.spec_direct_mode=spec_direct_mode
        if self.spec_direct_mode not in ("qualified","exact"):raise ValueError("unknown speculative direct mode")
        self.spec_prune_native_union=bool(spec_prune_native_union and self.spec_direct and self.spec_direct_mode=='exact')
        self.spec_timing=None
        if self.spec_rowwise and spec_timing:
            from lighthead.integration.vllm.spec_timing import SpecGraphTiming
            self.spec_timing=SpecGraphTiming(head_detail=getattr(head,"split_bits",None) is None)
        if self.spec_rowwise:
            self.spec_force_rows=torch.zeros(m,device=dev,dtype=torch.bool)
            self.spec_actual_m=torch.full((),m,device=dev,dtype=torch.int32)
        self.greedy_target = greedy_target
        self.greedy_direct=bool(greedy_direct)
        self.greedy_seed_mode=greedy_seed_mode
        if self.greedy_direct and (not greedy_logits or x.dtype!=torch.float16 or not (greedy_target or draft_targets is not None)):
            raise ValueError('direct greedy requires FP16 token-only target or mapped draft')
        if greedy_seed_mode!='native' and not self.greedy_direct:
            raise ValueError('indexed seed is restricted to certified direct greedy')
        self.rowwise_target = greedy_target and row_fallback and m > 1 and not self.greedy_direct
        if not self.rowwise_target and not self.greedy_direct:
            self._keys={c:torch.full((m,c),n,device=dev,dtype=torch.int32) for c in self.active_caps}
            self._values={c:torch.full((m,c),-torch.inf,device=dev,dtype=x.dtype) for c in self.active_caps}
        self.compact_memory=bool(compact_memory and not greedy_logits and len(self.active_caps)==1)
        scratch=getattr(head,'shared_workspace',None)
        dense=scratch is not None and bool(getattr(scratch,'dense',None)) and self.compact_memory
        filtered=scratch.dense_view('filtered',m,n) if dense else None
        logits=scratch.dense_view('logits',m,n) if dense else None
        self.fp64 = fp64
        self.draft_targets = draft_targets
        self.stock_draft_tokens = stock_draft_tokens
        self.draft_rescue_q=int(draft_rescue_q) if self.greedy_direct and draft_targets is not None else 0
        if self.draft_rescue_q:
            if not 1<=self.draft_rescue_q<=m//2:raise ValueError('draft rescue geometry')
            self.draft_rescue_stats=torch.zeros(4,device=dev,dtype=torch.int64)
            self.draft_force_rows=torch.zeros(m,device=dev,dtype=torch.bool)
        if draft_targets is not None:
            self.draft_tokens = torch.empty(m, device=dev, dtype=torch.int64)
        if greedy_target:
            self.target_tokens = torch.empty((m, 3), device=dev, dtype=torch.int64)
        if not greedy_logits:
            self.samplers={c:BatchSampler(m,n,c,dev,head.sample_k,p,temp,fp64,dynamic=dynamic,dtype=x.dtype,filtered_buffer=filtered) for c in self.active_caps}
            self.sampler=self.samplers[self.capmax]
            self._materializers={c:s.materialize for c,s in self.samplers.items()}
            # Only capacity-dependent scaled buffers differ. The native sampler and
            # final output are common, including RNG state and temperature.
            for s in self.samplers.values():
                for name in ('mapping','seeds','pos','temperature','K','P','filtered','threshold','good','reason','force','token','route'):
                    setattr(s,name,getattr(self.sampler,name))
            self.sampler.materialize=lambda keys:self._materializers[self.audit_capacity()](keys)
        self.enabled=torch.ones(len(self.active_caps),device=dev,dtype=torch.bool)
        self.init_stats(x,caps,padding)
        if self.spec_sampling:
            from .spec_sampling import init_sampling
            init_sampling(self,x,head.sample_k)
            if self.spec_compact:
                from .spec_compact_path import init_compact
                # BatchPath finalizes this geometry after compact buffers are allocated.
                self.n=n
                init_compact(self,x)
        self.active_m=self.stats_m if skip_padding_rows and m>1 and len(self.active_caps)==1 and not greedy_logits else None
        self.query_rescue=bool(query_rescue and self.compact_memory and not greedy_logits and m>=16 and getattr(head,'softcap',None) is None)
        if not greedy_logits:
            self.sampler.actual_m=self.active_m
            if self.query_rescue:self.sampler.enable_query_rescue(4,x.dtype)
        BatchPath.__init__(self,head,x,'union',caps,{c:m for c in self.active_caps},seed_count,graph,keep_logits=not greedy_target and draft_targets is None,logits_buffer=logits,release_warm=self.compact_memory)
        self.reset_stats()

    def reset_stats(self):
        super().reset_stats()
        if getattr(self,'draft_rescue_q',0):self.draft_rescue_stats.zero_()
        if getattr(self,"spec_compact",False):
            self.spec_direct_count.zero_()
            self.spec_sampler_rescue_count.zero_()

    def execute(self,if_body,warm=False):
        x=self.x;h=self.head;m=self.m;n=self.n;dev=x.device;capmax=self.capmax
        if self.greedy_direct:
            from .greedy_direct import execute_greedy_direct
            # Unlike native union rescore, the direct path carries row-local
            # stock-logit uncertainty bounds all the way to the token ID.
            self.state=h.candidates_dynamic(x,self.seed_cap,self.seed_count,
                rowwise=True,seed_mode=self.greedy_seed_mode)
            if self.draft_rescue_q:
                self.state['bad'].bitwise_or_(self.draft_force_rows.to(self.state['bad'].dtype))
            tokens=execute_greedy_direct(self,if_body,self.state)
            count_greedy_route[(1,)](self.route,self.route_counts,num_warps=1)
            return tokens
        if self.rowwise_target:
            self.state = h.candidates_dynamic(x, self.seed_cap, self.seed_count, rowwise=True)
            tokens=execute_rowwise_target(self, if_body, self.state)
            count_greedy_route[(1,)](self.route,self.route_counts,num_warps=1)
            return tokens
        if self.spec_rowwise:
            from .spec_row_rescue import execute_rowwise_sampling
            if self.spec_timing:self.spec_timing.mark('start')
            self.state=h.candidates_dynamic(x,self.seed_cap,self.seed_count,rowwise=True,actual_m=self.spec_actual_m,
                head_events=self.spec_timing.head_events if self.spec_timing else None,
                candidate_overlap=bool(self.spec_timing and self.spec_timing.candidate_overlap),
                seed_detail_events=self.spec_timing.seed_events if self.spec_timing else None,
                seed_selector={1:'tile_max',2:'tile_max2',4:'tile_max4'}[self.spec_tile_max_per_tile] if self.spec_tile_max_seed else 'tiled' if self.spec_tiled_seed else 'native',
                seed_mode='native' if self.spec_direct and self.spec_direct_mode=='qualified' else None)
            # execute_rowwise_sampling marks successfully completed rows bad
            # to exclude them from later rescue. Preserve the actual screening
            # validity before that mutation, only for the opt-in diagnostic.
            if self.spec_timing and self.spec_timing.candidate_overlap:
                self.state['overlap_screen_bad']=self.state['bad'].clone()
            if self.spec_timing:self.spec_timing.mark('screen')
            logits=execute_rowwise_sampling(self,if_body,self.state)
            count_greedy_route[(1,)](self.route,self.route_counts,num_warps=1)
            return logits
        samp = None if self.greedy_logits else self.sampler
        timing=self.ordinary_timing
        if timing:timing.mark('start')
        # Greedy paths use the fixed K=1 on the head and need no large-K branch.
        runtime_k = None if self.greedy_logits else samp.K
        full_linear=F.linear
        softcap=getattr(h,'softcap',None)
        # The original seed GEMM has its own independently qualified shape.
        # Final capacity may be smaller than M*seed_count when rows overlap.
        s=h.candidates_dynamic(x,self.seed_cap,self.seed_count,runtime_k=runtime_k,max_k=capmax,if_body=if_body,actual_m=self.active_m,seed_mode='native' if self.direct_fused else None,
            head_events=timing.head_events if timing else None);self.state=s;bad=s['bad'].clone();self.bad=bad
        if timing:timing.mark('screen')
        self.route.zero_();self.used_capacity.zero_()
        if samp is not None:
            samp.route.zero_();samp.reason.fill_(3)
        if self.direct_exact:
            from .ordinary_direct import execute_exact_direct
            uc=execute_exact_direct(self,s,bad,if_body)
        elif self.direct_fused:
            from .direct_rescore import execute_direct
            uc=execute_direct(self,s,bad,if_body)
        else:
            ui=torch.empty(capmax,device=dev,dtype=torch.int32);uc=torch.zeros(1,device=dev,dtype=torch.int32)
            if m==1:pack_final[(tr.cdiv(capmax,128),)](s['seed'],s['terminal_lists'][0],s['terminal'],s['mask'],ui,uc,bad,n,self.seed_count,capmax,128,num_warps=4)
            else:
                compact_candidates(s,ui,uc,bad,n,m,capmax,use_sparse=ordinary_sparse_enabled(h),
                                   actual_m=self.active_m)
            self.packed_ids=ui;self.packed_count=uc
            flags=torch.empty(len(self.active_caps),device=dev,dtype=torch.bool)
            plan[(1,)](uc,s['ok'],self.force,bad,self.enabled,flags,n,tuple(self.active_caps),num_warps=1)
            # All GPU conditions are flat, not nested CUDA conditional graphs.
            for i,c in enumerate(self.active_caps):
                def head_branch(c=c):
                    keys=self._keys[c];valsout=self._values[c]
                    if m==1 and self.policy=='qualified':
                        vals=h.native_linear(x,self.gather(s['terminal_lists'][0],s['terminal'],c,bad))
                        pack_m1[(tr.cdiv(c,128),)](s['seed'],s['seed_values'],s['terminal_lists'][0],s['terminal'],vals,keys,valsout,bad,n,self.seed_count,c,c,128,num_warps=4)
                    else:
                        vals=h.native_linear(x,self.gather(ui,uc,c,bad))
                        if self.policy=='interval':native_rows[(c,m)](x,h.w,h.wn,s['hn'],ui,uc,s['mask'],vals,bad,bad,bad,n,self.d,c,h.acc,tr.next_power_of_2(self.d),False,True,ActualM=self.active_m,num_warps=4,enable_fp_fusion=False)
                        pack_union[(tr.cdiv(c,128),m)](ui,uc,vals,s['mask'],keys,valsout,bad,n,c,c,128,ActualM=self.active_m,num_warps=4)
                    self.route.fill_(1);self.used_capacity[0].fill_(c)
                    if self.draft_targets is not None:
                        candidate_argmax[(m,)](
                            keys, valsout, self.draft_targets, self.draft_tokens, bad,
                            n, c, tr.next_power_of_2(c), True, num_warps=4,
                        )
                        return
                    if self.greedy_target:
                        candidate_argmax[(m,)](
                            keys, valsout, None, self.target_tokens, bad,
                            n, c, tr.next_power_of_2(c), False, num_warps=4,
                        )
                        return
                    if self.greedy_logits:
                        # Token-only draft or stochastic target support. For
                        # stochastic verification the compact top-p certificate
                        # fails closed before handing raw logits to vLLM.
                        if self.spec_sampling:
                            from .spec_sampling import certify_support
                            certify_support(self,keys,valsout,bad,c)
                        self.y.fill_(-torch.inf)
                        sk.scatter[(tr.cdiv(c,128),m)](keys,valsout,self.y,n,c,128,num_warps=4)
                        return
                    if len(self.active_caps)==1:return # use original one-cap sampler below
                    q=self.samplers[c];q.scaled.copy_(softcap.compact(valsout,keys,n) if softcap is not None else valsout)
                    # A pack failure never reaches the compact sampler as a valid head.
                    q.certify_and_draw(keys,(bad[0]==0).reshape(()))
                if_body(flags[i],head_branch)
        def fallback():
            if self.draft_targets is not None:
                self.draft_tokens.copy_(self.stock_draft_tokens(x))
            elif self.greedy_target:
                stock_target_tokens(full_linear(x,h.w), self.target_tokens, self.fp64)
            elif self.greedy_logits:
                self.y.copy_(full_linear(x,h.w))
            self.route.zero_();self.used_capacity.zero_()
        flag=torch.empty((),device=dev,dtype=torch.bool);fallback_flag[(1,)](self.route,bad,flag,num_warps=1);if_body(flag,fallback)
        if self.greedy_logits:
            count_greedy_route[(1,)](self.route,self.route_counts,num_warps=1)
            if self.draft_targets is not None:return self.draft_tokens
            if self.greedy_target:return self.target_tokens
            return self.y
        if timing:timing.mark('head_fallback')
        head_good=self.route==1
        if len(self.active_caps)==1:
            c=self.active_caps[0]
            samp.scaled.copy_(softcap.compact(self._values[c],self._keys[c],n) if softcap is not None else self._values[c])
            samp.certify_and_draw(self._keys[c],head_good)
        # The compact sampler owns eligible requests, including fallback. A
        # rejected certificate never returns an uninitialized/stale token.
        # Keep the original route for accounting. All fallback work stays in
        # a GPU conditional node; no Qrita/FlashInfer global patch is needed.
        def full_fallback():
            self.y.copy_(full_linear(x,h.w))
            return softcap.transform(self.y) if softcap is not None else self.y
        # The ordinary serving plan has one final capacity and a fixed key buffer.
        candidate_keys = self._keys[self.capmax] if len(self.active_caps) == 1 else None
        samp.finish_dynamic(head_good,full_fallback,if_body,keys=candidate_keys,query=(x,lambda rows:full_linear(rows,h.w)) if self.query_rescue else None)
        samp.restore_direct_tokens()
        if timing:timing.mark('sampler')
        if self.direct_token:
            from .ordinary_direct import account_token_routes
            account_token_routes(self)
        self.account_route(samp,uc)
        if timing:timing.mark('end')
        return samp.token
