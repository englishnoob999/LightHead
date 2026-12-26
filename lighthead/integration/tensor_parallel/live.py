"""TP2 collective-graph serving and distributed greedy and stochastic speculative targets."""
import functools,inspect,json,os
from pathlib import Path
from collections import Counter
from lighthead.utils.common import write,sha
from lighthead.integration.shape_policy import dispatch_shapes
from .contract import geometry,choose_cap
from .strategies import STRATEGY,select_graph
_installed=False
_flush=None


def flush_worker(worker,reset=False):
    """Public vLLM collective_rpc callable. Runs only BETWEEN timed waves."""
    if _flush is None:
        from lighthead.integration.runtime_compat import missing_hook_reason
        raise RuntimeError('LightHead TP2 snapshot hook was not installed: '+missing_hook_reason())
    return _flush(reset)


def reset_counters(state):
    """Keep Native qualification/geometry; clear only measurement counters."""
    if state['bad']!=0:raise RuntimeError('cannot reset failed validation')
    state['counts'].clear();state.pop('profile_samples',None);state.get('meta',{}).pop('capture_local_stats',None)
    for shape in state['shapes'].values():
        for key in list(shape):
            if key in ('audited','sparse','global_fast','global_fallback','sparse_global_fast','both_sparse_global_fast','compact_certified','candidate_native','union_sum','union_max','local_steps','union_measured_steps','shadow_checked_rows','shadow_mismatch_rows','shadow_native_not_in_packet','shadow_ref_rank_bad','shadow_actual_rank_bad','fast_rows','attempted_rows','primary_rows','sparse_rescue_rows','dense_fallback_rows','full_stock_rows','compact_sampler_rescue_rows') or key.startswith(('sampler_route','sampler_reason','local_wire_','local_cutoff_','local_support_','rank_local_','shadow_','timed_sampler_route')):
                shape[key]=0


def install(runtime_config):
    global _installed,_flush
    if _installed:return
    import torch,torch.distributed as dist,vllm
    import torch.nn.functional as F
    from vllm.distributed import get_tensor_model_parallel_rank,get_tensor_model_parallel_world_size,get_tp_group,get_pp_group,tensor_model_parallel_all_gather
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState
    from vllm.v1.worker.gpu.sample import sampler as mod
    from vllm.v1.sample.ops import topk_topp_sampler as fmod
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
    from lighthead.sampling.policy import Policy,allowed,fixed_mixed_prefill_enabled,resolve_sampling_rows,MIXED_SCHEDULE
    from lighthead.sampling.sampler import check_native
    from lighthead.core.compact.graph import qualify_temperature
    from lighthead.data.checkpoint_tools.capture import digest
    from lighthead.native.qualification_tools.dispatch import bits_bad
    from lighthead.native.lt_backend.native import open_library
    from lighthead.native.lt_backend.gate import geometry as capacity_grid
    from lighthead.integration.vllm.shard import build_shard_head
    from lighthead.integration.vllm.live import fingerprint
    from lighthead.integration.vllm.contract import validate_config,head_model,model_state_ok,model_class_issue,projection_issues,class_name,GEMMA4_TYPES,QWEN4_TYPES
    from lighthead.integration.vllm.speculative import verification_issue,speculative_api_issue,log_spec_bypass
    from lighthead.integration.vllm.greedy_target import sample_target
    from .path import LocalPath
    from .sampler import DeferredSampler
    from .speculative import DistributedGreedyProjection,merge_winners,shard_range,target_capacities,target_supported,qualify_distributed_padding
    from .speculative_sampling import DistributedStochasticProjection,DistributedCompactOutput,merge_candidates,qualify_distributed_padding_sampling
    from lighthead.integration.vllm.spec_sampling import target_sampling_enabled,target_sampling_k,native_verify
    cfg=runtime_config
    if not cfg.get('public_startup') or cfg.get('strategy')!=STRATEGY:
        raise ValueError('TP2 requires public full-gather collective graph configuration')
    mode=cfg['mode'];root=Path(cfg['root']);opt=cfg['sampler'];ms=cfg['batch_sizes']
    dynamic=bool(cfg.get('serving_dynamic'))
    mixed_prefill=fixed_mixed_prefill_enabled(cfg)
    pad_m=bool(mode=='speed' and cfg.get('pad_m') and cfg.get('execution_mode')=='performance')
    from lighthead.integration.runtime_compat import relaxed_runtime,performance_compatibility,version_issue,configure_reference_sampler,runner_api_issue,bf16_enabled
    relaxed=relaxed_runtime(cfg)
    compatible=performance_compatibility(cfg)
    issue=version_issue(vllm.__version__,relaxed=compatible)
    if issue:raise RuntimeError(issue)
    if mode not in ('stock','speed') or not cfg['assume_native_rn'] or not cfg['assume_humming_rn']:raise RuntimeError('LightHead TP2 requires explicit RN assumptions')
    if not cfg.get('speculative_runtime'):check_native(strict=not relaxed)
    native=fmod.apply_top_k_top_p_pytorch
    old_runner=GPUModelRunner.sample;old_sample=mod.Sampler.sample;old_load=GPUModelRunner.load_model;old_execute=GPUModelRunner.execute_model;old_apply=LogitsProcessor._apply_head
    issue=runner_api_issue(GPUModelRunner,mod.Sampler)
    if issue:raise RuntimeError(f'LightHead incompatible vLLM {vllm.__version__}: {issue}')
    if not dynamic:configure_reference_sampler()
    late_init=os.getenv('LIGHTHEAD_EXPERIMENTAL_TP2_LATE_INIT')=='1'
    if late_init and (not dynamic or mode!='speed' or cfg.get('speculative_runtime') or not relaxed):
        raise RuntimeError('TP2 late init requires ordinary performance serving')
    pending_init={}
    initialized_stock=bool(dynamic and mode=='speed' and not cfg.get('speculative_runtime') and
        os.getenv('LIGHTHEAD_DECODE_PROFILE_DIR') and os.getenv('LIGHTHEAD_TP2_INITIALIZED_STOCK')=='1')
    release_initialized=os.getenv('LIGHTHEAD_TP2_RELEASE_INITIALIZED')=='1'
    if release_initialized and not (initialized_stock and late_init):
        raise RuntimeError('TP2 release requires initialized Stock and late init diagnostics')
    startup_cut=os.getenv('LIGHTHEAD_TP2_STARTUP_CUT')
    if startup_cut and (startup_cut not in ('metadata','native','warmup','captured','single_replay','single_replay_local','single_replay_no_if','single_replay_empty_if','single_replay_keep_tiled','single_replay_keep_dense','single_replay_keep_sampler','single_replay_keep_dense_gemm','single_replay_keep_dense_post','single_replay_keep_dense_no_topk','single_replay_side','bypass_replayed','forced_replayed','replayed','collective') or not initialized_stock or not late_init or release_initialized):
        raise RuntimeError('TP2 startup cut requires late initialized Stock diagnostic')
    serving_timing=bool(dynamic and not cfg.get('speculative_runtime') and os.getenv('LIGHTHEAD_TP2_SERVING_PROFILE')=='1')
    serving_shadow=bool(dynamic and not cfg.get('speculative_runtime') and os.getenv('LIGHTHEAD_TP2_SERVING_SHADOW')=='1')
    serving_diag=bool(dynamic and not cfg.get('speculative_runtime') and
        (serving_timing or serving_shadow or os.getenv('LIGHTHEAD_TP2_SERVING_DIAGNOSTICS')=='1'))
    profile=bool(cfg.get('profile',False)) or serving_timing
    query_fallback=bool(cfg.get('tp2_query_fallback',False))
    explicit_dense_lt=os.getenv('LIGHTHEAD_EXPERIMENTAL_TP2_EXPLICIT_DENSE_LT')=='1'
    dense_topk_triton=os.getenv('LIGHTHEAD_EXPERIMENTAL_TP2_DENSE_TOPK_TRITON')=='1'
    if dense_topk_triton and (not dynamic or mode!='speed' or (not cfg.get('speculative_runtime') and not query_fallback)):
        raise RuntimeError('Triton dense Top-k requires TP2 query fallback or stochastic target')
    if explicit_dense_lt and (not dynamic or mode!='speed' or cfg.get('speculative_runtime') or not query_fallback or not cfg.get('bf16_stock_precision')):
        raise RuntimeError('explicit dense Lt requires ordinary TP2 BF16 Stock precision and query fallback')
    spec_global_requested=bool(dynamic and cfg.get('speculative_runtime') and os.getenv('LIGHTHEAD_TP2_SPEC_GLOBAL_CUTOFF','1')!='0')
    spec_device_requested=bool(dynamic and cfg.get('speculative_runtime') and os.getenv('LIGHTHEAD_TP2_SPEC_TIMING')!='1' and os.getenv('LIGHTHEAD_TP2_SPEC_DEVICE_FALLBACK')=='1')
    device_fallback_requested=bool(dynamic and query_fallback and not cfg.get('speculative_runtime') and not serving_timing and os.getenv('LIGHTHEAD_TP2_DEVICE_FALLBACK')=='1')
    skip_padding_rows=bool(pad_m and query_fallback and cfg.get('skip_padding_rows',True))
    seed_mode=cfg.get('tp2_seed_mode','native')
    from lighthead.integration.defaults import tp2_query_defaults
    _,query_mode=tp2_query_defaults(2,fallback=query_fallback,mode=cfg.get('tp2_query_mode'),seed_mode=seed_mode)
    query_shadow=bool(cfg.get('tp2_query_shadow',False))
    if seed_mode!='native' and (not query_fallback or seed_mode not in ('rowwise','rowwise_splitk')):raise ValueError('rowwise seed requires optimized query path')
    global_threshold=query_mode=='direct_fused_global'
    if global_threshold and (not query_fallback or seed_mode!='native'):raise ValueError('global threshold requires native-seed collective graph')
    if query_shadow and (not query_fallback or dynamic or profile):raise ValueError('query shadow requires fixed diagnostic query route')
    if query_fallback and cfg['variant'] not in ('progressive_int5','progressive_int6','progressive_int7'):
        raise ValueError('query fallback requires public three-stage progressive INT5/6/7 full_gather_graph speed mode')
    state=dict(runner=None,paths={},dispatch={},m=0,verification=None,policy=Policy(opt['k'],opt['p'],opt['temperature'],dynamic=dynamic,allow_mixed=mixed_prefill),counts=Counter(),shapes={},bad=0,rank=None,meta={})
    startup_diag=None
    if os.getenv('LIGHTHEAD_DEV_DIAGNOSTICS_DIR') and os.getenv('LIGHTHEAD_DEV_STARTUP_DIAGNOSTICS')=='1':
        from lighthead.integration.startup_diagnostics import RankDiagnostics
        startup_diag=RankDiagnostics(torch,root)
    def snapshot(stage,**fields):
        if startup_diag is not None:
            startup_diag.snapshot(state['rank'],stage,**fields)
    def save():
        if state['rank'] is None or not os.getenv('LIGHTHEAD_DEV_DIAGNOSTICS_DIR'):return
        if profile:
            from .profiling import summarize
            state['meta']['profile']=summarize(state)
        write(root/f'rank{state["rank"]}.json',dict(complete=False,mode=mode,key=state.get('key'),bad=state['bad'],shapes=state['shapes'],counts=dict(state['counts']),meta=state['meta']))
    @torch.inference_mode()
    def flush(reset=False):
        if state['rank'] is None:raise RuntimeError('TP2 worker model was not loaded')
        if not state['meta'].get('ready'):
            if reset:raise RuntimeError('TP2 worker not ready: '+str(state['meta'].get('startup_rejection','inspect worker.log')))
            save()
            return dict(rank=state['rank'],mode=mode,scope='startup')
        # All synchronizations and JSON serialization happen outside llm.generate.
        torch.cuda.synchronize()
        if reset:
            reset_counters(state)
            for path in state['paths'].values():
                for item in (path if isinstance(path,list) else [path]):item.stats.zero_()
            torch.cuda.synchronize()
            state['meta']['diagnostic_scope']='timed_waves'
        if not reset and query_fallback and mode=='speed':
            for sm,path in state['paths'].items():
                metrics=path.stats.tolist()[3:]
                local_metrics=dict(zip(('rank_local_fused_rows','rank_local_tiled_rows','rank_local_terminal_candidates',
                     'rank_local_terminal_valid_rows','rank_local_head_rows'),metrics))
                state['meta'].setdefault('capture_local_stats',{})[str(sm)]=local_metrics
                # Existing exact-only reports retain their original fields.
                if not any(state['counts'].get(f'padded_steps_m{m}',0) for m,b in state['dispatch'].items() if b==sm):
                    state['shapes'][str(sm)].update(local_metrics)
        if startup_diag is not None:
            startup_diag.snapshot(state['rank'],'flush',flush=True,reset=bool(reset))
        save()
        return dict(rank=state['rank'],mode=mode,scope=state['meta'].get('diagnostic_scope','startup'))
    _flush=flush
    def agree(flag,device):
        # Collective outside the CUDA graph, scoped to this TP group.
        t=torch.tensor([int(flag)],device=device,dtype=torch.int32)
        dist.all_reduce(t,group=get_tp_group().device_group)
        return int(t.item())
    @torch.inference_mode()
    def initialize_loaded(self,result):
        state['runner']=self;rank=get_tensor_model_parallel_rank();state['rank']=rank
        tp=get_tensor_model_parallel_world_size()
        if tp<2 or get_pp_group().world_size!=1:raise RuntimeError('LightHead sharded head requires TP>=2 and PP1')
        state['meta']=dict(ready=False,rank=rank,tp=tp,mode=mode,reference='pytorch_native',variant=cfg['variant'],mixed_prefill_enabled=mixed_prefill,padding_enabled=pad_m,skip_padding_rows_enabled=skip_padding_rows)
        snapshot('model_loaded')
        if mode=='stock':state['meta']['ready']=True;save();return result
        use_dense_topk=dense_topk_triton
        spec=getattr(self,'speculative_config',None)
        has_spec=spec is not None or getattr(self,'speculator',None) is not None
        spec_target=dynamic and target_supported(self,spec,RejectionSampler)
        spec_k=(target_sampling_k(cfg['seed_count']) if spec_target and tp==2 and target_sampling_enabled() else None)
        if use_dense_topk and has_spec and (spec_k is None or max(64,2*spec_k)+1>256):
            raise RuntimeError('Triton speculative dense Top-k requires a supported stochastic target and W+1<=256')
        from lighthead.integration.vllm.speculative import experimental_mtp_target
        mtp_target=bool(spec_target and spec_k is not None and tp==2 and experimental_mtp_target(spec))
        def model_contract():
            model_type=self.model_config.hf_config.model_type
            if ((has_spec or tp>2) and model_type in GEMMA4_TYPES+QWEN4_TYPES
                    and not (mtp_target and model_type in QWEN4_TYPES)):
                raise RuntimeError('Gemma4/Qwen3.8/Qwen4 sharded acceleration requires ordinary TP2 sampling')
            if (has_spec or tp>2) and not spec_target:
                from lighthead.integration.vllm.speculative import target_configuration_issue
                raise RuntimeError('sharded speculative target: '+(target_configuration_issue(self,spec,RejectionSampler) or 'requires dynamic serving'))
            model=self.model;hf=self.model_config.hf_config
            issue=model_class_issue(model,hf,require_vocab_alignment=not spec_target,performance=compatible)
            if issue is not None:raise RuntimeError('unsupported sharded model family: '+issue)
            model=head_model(model,hf,performance=compatible);lm=model.lm_head;lp=model.logits_processor;w=getattr(lm,'weight',None)
            if w is None:raise RuntimeError('missing floating LM head weight')
            if not callable(getattr(getattr(lm,'quant_method',None),'apply',None)):
                raise RuntimeError('TP2 requires a callable local LM head quant_method.apply')
            if spec_target:
                reason=speculative_api_issue()
                if reason:raise RuntimeError(reason)
                n,d=validate_config(hf.to_dict(),require_vocab_alignment=False,performance=compatible)
                if d%256:raise RuntimeError('speculative head requires 256-aligned hidden size')
                stride=int(lm.num_embeddings_per_partition)
                start,end=shard_range(n,stride,tp,rank)
            else:
                n,d,stride=geometry(hf.to_dict(),performance=relaxed)
                start,end=rank*stride,(rank+1)*stride
            progressive=cfg['variant'] in ('progressive_int5','progressive_int6','progressive_int7')
            new_model=hf.model_type in GEMMA4_TYPES+QWEN4_TYPES
            ordinary16=tp==2 and not has_spec and mode=='speed' and progressive
            bf16_mtp=bool(mtp_target and cfg.get('bf16_mtp_target') and compatible and progressive and w.dtype==torch.bfloat16)
            native16=ordinary16 or bf16_mtp
            gemma_softcap=(ordinary16 and (relaxed or hf.model_type in GEMMA4_TYPES) and getattr(lp,'soft_cap',None) is not None
                           and (isinstance(lp,LogitsProcessor) if relaxed else type(lp) is LogitsProcessor) and query_fallback)
            issues=projection_issues(model,hf,lm,lp,shape=(stride,d),vocab=n,tp=tp,
                model_dtype=self.model_config.dtype,allowed_dtypes=(torch.float16,torch.bfloat16) if native16 else (torch.float16,),
                quant_methods=(UnquantizedEmbeddingMethod,UnquantizedLinearMethod),allow_softcap=gemma_softcap,performance=compatible)
            if d%256 and not progressive:issues.append('non-256 hidden size requires ordinary progressive screening')
            if new_model and not native16 and not relaxed and not (mtp_target and hf.model_type in QWEN4_TYPES):issues.append('new model TP2 requires ordinary public three-stage progressive full_gather_graph')
            if not relaxed and hf.model_type in GEMMA4_TYPES and getattr(lp,'soft_cap',None) is not None and not gemma_softcap:
                issues.append('Gemma4 TP2 softcap requires --tp2-query-fallback and exact reviewed LogitsProcessor')
            if w.dtype==torch.bfloat16:
                from lighthead.bounds.bf16 import weight_domain_ok
                if (not (bf16_mtp or (ordinary16 and query_fallback)) or seed_mode!='native'
                    or not bf16_enabled(performance=relaxed or bf16_mtp)
                    or (bf16_mtp and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction and not cfg.get('bf16_stock_precision'))
                    or not 2.**-20<=opt['temperature']<=2.**20 or not weight_domain_ok(w)):
                    issues.append('BF16 TP2 requires native seed, qualified ordinary query fallback or MTP target, bounded temperature and supported weight domain')
            if not (model_state_ok(self.model_state,hf,speculative=True) if spec_target else model_state_ok(self.model_state,hf,performance=relaxed)):
                issues.append(f'unsupported model_state={class_name(self.model_state)}')
            if type(self.sampler) is not mod.Sampler:issues.append(f'unsupported sampler={class_name(self.sampler)}')
            if getattr(self,'lora_config',None) is not None:issues.append('LoRA active')
            if issues:raise RuntimeError('unsupported sharded model/state/head layout: '+'; '.join(issues))
            si=lm.shard_indices
            if si.org_vocab_start_index!=start or si.org_vocab_end_index!=end or si.num_org_vocab_padding!=stride-(end-start):
                raise RuntimeError('unexpected TP shard order/padding')
            if spec_target and (lm.num_added_embeddings!=0 or lm.org_vocab_size_padded!=tp*stride):
                raise RuntimeError('unexpected added or nonuniform vocabulary partition')
            # The strict reference uses a full-logits gather. In serving the
            # hook replaces the entire sample() call: qualified steps gather
            # compact candidates and return full-batch token IDs on both ranks;
            # all bypass/fallback steps retain the original batch sharder.
            if not dynamic and getattr(self,'batch_sharder',None) is not None:raise RuntimeError('LightHead TP2 verification requires disabled sampler batch sharding')
            return model,hf,lm,lp,w,n,d,stride,start,end
        problem=None
        try:local=model_contract()
        except (AttributeError,RuntimeError,ValueError,KeyError,TypeError) as e:problem=str(e);local=None
        # The model is loaded on the worker device on both ranks. Vote even
        # if a local model or layout is unsupported. Never unilateral bypass.
        device=self.device
        if agree(local is not None,device)!=tp:
            state['disabled']=True;state['meta']['startup_rejection']=problem or 'peer model unsupported'
            print(f'[LightHead] TP{tp} Stock only:',state['meta']['startup_rejection'],flush=True);save();return result
        model,hf,lm,lp,w,n,d,stride,start,end=local
        s=end-start

        def recovery_memory_ok(*,rows,speculative=False,softcap=False):
            from lighthead.integration.defaults import serving_recovery_min_bytes
            free,_=torch.cuda.mem_get_info(w.device)
            # Before vLLM's KV allocation, reserve explicit cache bytes.
            cache=getattr(self,'cache_config',None) or getattr(self.vllm_config,'cache_config',None)
            kv=max(0,int(getattr(cache,'kv_cache_memory_bytes',0) or 0))
            need=serving_recovery_min_bytes(w.numel()*w.element_size(),n,rows,speculative=speculative,softcap=softcap)+kv
            available=free+max(0,torch.cuda.memory_reserved(w.device)-torch.cuda.memory_allocated(w.device))
            ok=agree(available>=need,w.device)==tp
            if not ok:
                print(f'[LightHead] TP2 device recovery rank={rank} skipped: local available={available} required_floor={need} (includes KV reservation {kv}); host route retained',flush=True)
            return ok

        softcap=None
        if getattr(lp,'soft_cap',None) is not None:
            from lighthead.integration.vllm.softcap import Softcap16
            softcap=Softcap16(lp.soft_cap,w.device,w.dtype)
        if not spec_target or spec_k is not None:
            # Identical compact arithmetic and fixed packet shape are required
            # for independently derived fallback decisions. Check once, outside
            # the timed decode path; no rank-specific native sampler is used.
            import hashlib,triton
            props=torch.cuda.get_device_properties(w.device)
            contract=dict(name=props.name,cc=[props.major,props.minor],sms=props.multi_processor_count,torch=str(torch.__version__),cuda=torch.version.cuda,triton=triton.__version__,sampler=opt,speculative_k=spec_k,ms=ms,fp64=bool(self.sampler.use_fp64_gumbel),strategy=cfg['strategy'],mixed_prefill=mixed_prefill,padding=pad_m,skip_padding_rows=skip_padding_rows,query_fallback=query_fallback,query_mode=query_mode,seed_mode=seed_mode,query_shadow=query_shadow,device_fallback_requested=device_fallback_requested,spec_device_requested=spec_device_requested,spec_global_requested=spec_global_requested,device_admission_contract=(
                dict(sampler_type=class_name(self.sampler),processors=[type(t).__name__ for t in self.sampler.logits_processors],
                     flashinfer=bool(self.sampler.use_flashinfer),xpu=bool(self.sampler.use_xpu_sampler),
                     compute_nans=bool(self.sampler.compute_nans),return_sampling_mask=bool(self.sampler.return_sampling_mask))
                if device_fallback_requested or spec_device_requested else None),dtype=str(w.dtype),softcap=softcap.cap if softcap is not None else None,variant=cfg['variant'])
            signature=hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).digest()
            local=torch.tensor(list(signature),device=w.device,dtype=torch.uint8)
            peers=[torch.empty_like(local) for _ in range(2)]
            dist.all_gather(peers,local,group=get_tp_group().device_group)
            if not torch.equal(peers[0],peers[1]):
                state['disabled']=True;state['meta']['startup_rejection']='GPU/sampler contract differs between ranks';print('[LightHead] TP2 Stock only: GPU/sampler contract differs between ranks',flush=True);save();return result
            state['sync_contract']=contract
        before=torch.cuda.memory_allocated(w.device);reserved=torch.cuda.memory_reserved(w.device)
        from lighthead.integration.public_runtime import asset_for,final_norm,tp2_capacities,native_startup,prime_native
        startup_shapes=(target_capacities(cfg,n-(tp-1)*stride,sampling_k=spec_k) if spec_target
                        else {m:tp2_capacities(m,cfg) for m in ms})
        if not startup_shapes:
            state['disabled']=True;print(f'[LightHead] TP{tp} Stock only: no LM-head shape fits every shard',flush=True);return result
        shape_ms=list(startup_shapes)
        real_w=w[:s] if s!=stride else w
        if not cfg.get('tp2_assets_override'):
            wh=digest(w);real_wh=digest(real_w) if s!=stride else wh
            file,asset=asset_for(real_w,final_norm(model,hf,performance=compatible),real_wh,cfg['asset_cache']);r=dict(weight=wh,sha256=sha(file))
        else:
            assets=Path(cfg['tp2_assets_override']);man=json.loads((assets/'manifest.json').read_text());r=man['assets'][str(rank)];file=assets/r['file'];wh=digest(w)
            if not man.get('complete') or man['n']!=n or man['d']!=d or r['weight']!=wh or r['sha256']!=sha(file):raise RuntimeError('rank-specific asset mismatch')
            asset=torch.load(file,map_location='cpu',weights_only=True);real_wh=wh
        if not asset.get('data_free') or any(asset['meta'].get(k)!=v for k,v in dict(n=s,k=d,vocab=s,sha256_fp16=real_wh).items()):raise RuntimeError('rank metadata mismatch')
        stock=lambda x:old_apply(lp,lm,x,None)
        z=torch.zeros((1,d),device=w.device,dtype=w.dtype);stock(z);torch.cuda.synchronize(w.device)
        projection=F.linear
        lib=open_library(root/f'lt_rank{rank}')
        # Fingerprint source and binary identities. Exclude only run-local paths/mode.
        fixed={k:v for k,v in cfg.items() if k not in ('mode','root','cache_dir','asset_cache','batch_sizes','profile','tp2_assets_override')};fixed['asset']=str(file.resolve());fixed['tuning_plan_sha']=None
        key=fingerprint(w,wh,fixed,old_sample,old_runner);key['lt_version']=int(lib.lib.hs_version());key['rank']=rank;key['fp64_gumbel']=bool(self.sampler.use_fp64_gumbel);key['dispatch_env']={k:v for k,v in os.environ.items() if k.startswith(('CUBLAS_','TORCH_CUBLAS_','PYTORCH_CUDA_','NVIDIA_TF32_','VLLM_MARLIN_'))};key['tp']=tp;key['asset_sha256']=r['sha256'];key['projection_sha']=sha(inspect.getsourcefile(old_apply));key['quant_method_sha']=sha(inspect.getsourcefile(type(lm.quant_method)));key['model_state_sha']=sha(inspect.getsourcefile(type(self.model_state).compute_sample_logits));key['tensor_parallel_sources']={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')};key['precision']={'tf32':torch.backends.cuda.matmul.allow_tf32,'fp16_reduced':torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,'fp16_accum':getattr(torch.backends.cuda.matmul,'allow_fp16_accumulation',None),'bf16_reduced':torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction}
        key['tensor_layout']=dict(shape=list(w.shape),stride=list(w.stride()),dtype=str(w.dtype))
        if softcap is not None:key['softcap']=dict(cap=softcap.cap,source=sha(inspect.getsourcefile(type(lp))),adapter=sha(inspect.getsourcefile(type(softcap))))
        if spec_target:key['vocab_shard']=[start,end,stride];key['spec_sampling_k']=spec_k;key['spec_fast']=os.getenv('LIGHTHEAD_TP2_SPEC_FAST','1');key['spec_device_requested']=spec_device_requested;key['spec_global_requested']=spec_global_requested
        # Canonical JSON normalizes any tuples before evidence comparison.
        if not spec_target or spec_global_requested:key['collective_graph_contract']=dict(nccl=str(torch.cuda.nccl.version()),backend='dedicated_nccl_group',environment={k:v for k,v in os.environ.items() if k.startswith(('NCCL_','TORCH_NCCL_'))})
        signature_fallback=bool(compatible and mode=='speed' and not cfg.get('bf16_stock_precision'))
        key['allow_signature_fallback']=signature_fallback
        key=json.loads(json.dumps(key,sort_keys=True));state['key']=key
        seed_rows_by_shape={}
        if spec_target:
            from .speculative import uses_split_seeds
            seed_rows_by_shape={
                m:min(m,final//cfg['seed_count'])
                for m,(_,final) in startup_shapes.items() if uses_split_seeds(cfg,m)
            }
        seed_requirements={m:rows*cfg['seed_count'] for m,rows in seed_rows_by_shape.items()}
        snapshot('qualification_start')
        prepared=prime_native(cfg['cache_dir'],key,lib,w,startup_shapes,cfg['seed_count'],cfg['probes'],cfg['workspace_mib']*1024**2,cfg['full_algos'],seed_requirements=seed_requirements,allow_signature_fallback=signature_fallback)
        snapshot('qualification_end',fresh_ms=sorted(prepared))
        # Screen real rows only. Native descriptors above still qualify against
        # vLLM's original local GEMM width, including physical padding.
        # Bound startup caching pressure before the persistent graph captures.
        metadata_guard=None;head_problem=None;h=None
        try:
            from lighthead.core.metadata.memory import MetadataMemoryGuard
            metadata_guard=MetadataMemoryGuard(w.device)
            h,padded=build_shard_head(real_w,asset,cfg['variant'],ctas=cfg['ctas'],warps=cfg['warps'],pipeline=cfg['pipeline'],seed_backend=cfg['seed_backend'],memory_guard=metadata_guard)
            if metadata_guard is not None:
                metadata_guard.checkpoint('complete',force=True,report=True)
                state['meta']['metadata_memory']=metadata_guard.summary()
        except (ValueError,RuntimeError) as exc:
            head_problem=str(exc)
        del asset
        snapshot('metadata_ready')
        if agree(head_problem is None,w.device)!=tp:
            state['disabled']=True;state['meta']['startup_rejection']=head_problem or 'peer head metadata rejected'
            print(f'[LightHead] TP{tp} Stock only: {state["meta"]["startup_rejection"]}',flush=True);save();return result
        h.sample_k=(spec_k or 1) if spec_target else opt['k'];h.softcap=softcap;h.configure_initial_norms(not cfg.get('dev_full_audit',False))
        print(f'[LightHead] TP{tp} INT8 norm screening metadata ready={h.norm_int8_metadata is not None} FP32 sparse restore={h.norm_int8_recheck}',flush=True)
        def finish_cut(stage,qualified,**resources):
            if not startup_cut or startup_cut!=stage:raise RuntimeError('unexpected startup cut')
            if stage!='metadata' and not qualified:raise RuntimeError('startup cut has no qualified shapes')
            state.update(resources,startup_cut_reached=stage,startup_cut_shapes=tuple(sorted(qualified)))
            # Match the full control's CPU scheduling check; the runner still
            # unconditionally dispatches original Stock sampling.
            state['device_policy']=Policy(opt['k'],opt['p'],opt['temperature'],dynamic=True,allow_mixed=True,
                max_k=cfg['seed_count'],positive_temp_only=True,
                temperature_range=(2.**-20,2.**20) if w.dtype==torch.bfloat16 else None)
            state['device_schedule']=0
            state['meta']['startup_cut']=stage
            torch.cuda.synchronize(w.device)
            return result
        if startup_cut=='metadata':return finish_cut('metadata',(),head=h,lib=lib)
        dense_topk_qualified=set()
        def qualify_topk_width(width):
            from lighthead.native.lt_backend.dense_topk import qualify_dense_topk
            problem=None
            fresh=width not in dense_topk_qualified
            try:
                good=not fresh or (spec_target and h.n<width) or qualify_dense_topk(h.n,width,w.dtype,w.device)
            except Exception as exc:
                good=False;problem=str(exc)
            if agree(bool(good),w.device)!=tp:
                # Auto-selection is optional; a clean value/ID mismatch can
                # safely retain Native on every rank before capturing graphs.
                # Actual execution/compiler errors are not silently ignored.
                automatic='LIGHTHEAD_EXPERIMENTAL_TP2_DENSE_TOPK_TRITON' in cfg.get('serving_auto_flags',())
                if automatic and not spec_target and agree(problem is None,w.device)==tp:
                    print(f'[LightHead] automatic TP2 Triton dense Top-k rank={rank} qualification failed; retaining Native cutoff',flush=True)
                    return False
                raise RuntimeError(f'TP2 Triton dense Top-k qualification failed rank={rank}: {problem or "value/ID mismatch"}')
            if fresh:
                dense_topk_qualified.add(width)
                print(f'[LightHead] TP2 Triton dense Top-k rank={rank} qualified N={h.n} K={width}',flush=True)
            return True
        if use_dense_topk and not spec_target:
            use_dense_topk=qualify_topk_width(cfg['seed_count'])
        grid=None if spec_target else capacity_grid(s,h.sample_k,cfg['seed_count'],max(shape_ms),limit=2048)
        paths={};shapes={};samplers={}
        explicit_full_backends={} if explicit_dense_lt else None
        native_only_shapes=[]
        spec_verifiers={};spec_direct_shapes=[];spec_rescue_shapes={}
        if spec_k is not None:
            from lighthead.integration.vllm.spec_sampling import compact_enabled
            spec_fast=compatible and cfg.get('execution_mode')=='performance' and os.getenv('LIGHTHEAD_TP2_SPEC_FAST','1')!='0'
            spec_compact=spec_fast and compact_enabled(self)
        else:spec_fast=spec_compact=False
        configs={}
        spec_global=bool(spec_global_requested and spec_fast and spec_k is not None and
            cfg['variant'] in ('progressive_int5','progressive_int6','progressive_int7'))
        spec_threshold_group=None
        if spec_global and any(m>=16 for m in shape_ms):
            from .collective_graph import new_graph_group
            spec_threshold_group=new_graph_group(rank)
            state['spec_threshold_group']=spec_threshold_group
        if not spec_target:
            from .collective_graph import new_graph_group,CollectiveHeadGraph
            state['graph_group']=new_graph_group(rank)
            state['collective_graphs']={}
        scratch=None
        if cfg.get('share_workspace'):
            from lighthead.native.lt_backend.workspace import SharedWorkspace
            scratch=SharedWorkspace(real_w,max(shape_ms),max(c for cs,_ in startup_shapes.values() for c in cs),cfg['workspace_mib']*1024**2)
            h.shared_workspace=scratch
        hits=[];profiled=[];missing=[]
        for m in shape_ms:
            snapshot('shape_start',m=m)
            x=torch.zeros((m,d),device=w.device,dtype=w.dtype)
            requested,cap_request=startup_shapes[m]
            if spec_target:
                # The smallest shard can add its exact width to the grid.
                valid_capacity=max(requested)<=min(s,4096)
            else:
                valid_capacity=all(c in grid for c in requested)
            if not valid_capacity:raise RuntimeError('public capacity outside actual shard geometry')
            required=seed_requirements.get(m)
            b,q,caps,hit,_=native_startup(cfg['cache_dir'],key,lib,w,m,requested,cfg['seed_count'],cfg['probes'],stock,cfg['workspace_mib']*1024**2,cfg['full_algos'],cap_request,prepared=prepared,scratch=scratch,seed_required=required,allow_signature_fallback=signature_fallback)
            # Agree before any rank constructs a graph for this shape.
            if agree(cap_request in caps and any(c>=(m*cfg['seed_count'] if required is None else required) for c in caps),w.device)!=tp:
                if b is not None:b.close()
                missing.append(m);continue
            seed,cap=choose_cap(caps,seed_rows_by_shape.get(m,m),cfg['seed_count'],cap_request)
            if cap!=cap_request:
                raise RuntimeError('public TP2 rank capacity contract mismatch')
            (hits if hit else profiled).append(m)
            if startup_diag is not None:
                import hashlib
                descriptor_digest=hashlib.sha256(json.dumps(q,sort_keys=True).encode()).hexdigest()
                snapshot('native_restore_complete',m=m,cache_hit=hit,
                         qualification_sha256=descriptor_digest,seed_cap=seed,cap=cap)
            # Explicitly qualify local stock callable against actual F.linear before capture.
            projection_ok=True
            for test in (x,torch.randn_like(x)*.125):
                if bits_bad(stock(test),projection(test,w)):projection_ok=False
            if agree(projection_ok,w.device)!=tp:
                b.close();missing.append(m);print(f'[LightHead] M={m} Stock only: local projection mismatch',flush=True);continue
            if not spec_target and (relaxed or hf.model_type in GEMMA4_TYPES+QWEN4_TYPES or w.dtype==torch.bfloat16):
                # Compare raw local projection (and the exact native softcap)
                # with the actual full model-state projection on identical rows.
                gen=torch.Generator(device=w.device).manual_seed(17439+m)
                probe=torch.randn(x.shape,device=w.device,dtype=w.dtype,generator=gen)*.125
                raw=stock(probe)
                reference=self.model_state.compute_sample_logits(probe)
                expected=softcap.transform(raw) if softcap is not None else raw
                shard_ok=(reference is not None and reference.shape==(m,n) and reference.dtype==w.dtype
                          and not bits_bad(reference[:,start:end].contiguous(),expected.contiguous()))
                if agree(shard_ok,w.device)!=tp:
                    b.close();missing.append(m);print(f'[LightHead] M={m} Stock only: full projection differs from shard',flush=True);continue
            if spec_target:
                # Qualify the actual distributed projection before using the
                # independently qualified local shard as its reference.
                gen=torch.Generator(device=w.device).manual_seed(17439+m)
                test=torch.randn(x.shape,device=w.device,dtype=w.dtype,generator=gen)*.125
                reference=self.model_state.compute_sample_logits(test)
                shard_ok=(reference is not None and reference.shape==(m,n)
                          and reference.dtype==w.dtype
                          and not bits_bad(reference[:,start:end].contiguous(),stock(test)[:,:s].contiguous()))
                if agree(shard_ok,w.device)!=tp:
                    b.close();missing.append(m);continue
                h.bind_native(b)
                seed_rows=seed_rows_by_shape.get(m)
                # New large shapes require the directed FP16 interval check
                # for retained logits in addition to the Native descriptor test.
                policy='interval' if seed_rows is not None else cfg['policy']
                if spec_k is not None:
                    from lighthead.native.lt_backend.spec_sampling import validate_sampling_projection,topk_equivalent
                    def make_local(optimized,shared=False):
                        if optimized:
                            from .speculative_local import StochasticLocalPath
                            from lighthead.native.lt_backend.spec_row_rescue import qualify_rescue_sizes
                            rescue=qualify_rescue_sizes(lambda a:stock(a)[:,:s].contiguous(),
                                (x,test,probe),spec_k)
                            rescue=tuple(q for q in rescue if q>=4) or rescue
                            return StochasticLocalPath(h,x,sorted({seed,cap}),cap,cfg['seed_count'],
                                stock,policy,rank=rank,seed_rows=seed_rows,spec_vocab_start=start,
                                spec_vocab=n,rescue_sizes=rescue,direct=optimized!='union' and w.dtype==torch.float16,global_threshold=shared,dense_topk_triton=use_dense_topk)
                        return LocalPath(h,x,sorted({seed,cap}),cap,cfg['seed_count'],stock,
                            policy,rank=rank,dynamic=True,seed_rows=seed_rows,
                            spec_vocab_start=start,spec_vocab=n)
                    probe=torch.randn(x.shape,device=w.device,dtype=w.dtype,generator=gen)
                    ref2=self.model_state.compute_sample_logits(probe)
                    optimized=spec_fast and m>=16
                    if use_dense_topk and optimized:
                        qualify_topk_width(min(cap,max(64,2*spec_k))+1)
                    # Global direct and union use the same fixed-K packet
                    # certificate and unconditional MAX. Keep the original
                    # local route as a qualified startup fallback/ablation.
                    optimized_modes=(True,'union') if w.dtype==torch.float16 else ('union',)
                    attempts=[(r,True) for r in optimized_modes] if optimized and spec_threshold_group is not None else []
                    if optimized:attempts += [(r,False) for r in optimized_modes]
                    attempts.append((False,False))
                    for attempt,shared in attempts:
                        problem=None
                        try:
                            path=make_local(attempt,shared)
                            if shared:path.warm_local()
                        except Exception as exc:problem=str(exc);path=None
                        if agree(path is not None,w.device)!=tp:
                            print(f'[LightHead] TP2 speculative M={m} local route unavailable global_cutoff={shared}: {problem or "peer failed"}',flush=True)
                            accepted=False
                            if path is not None:del path
                            continue
                        # No collective is issued until both ranks vote that
                        # their local warmup and resources are ready.
                        # Capture errors are fatal rather than retrying a
                        # potentially half-captured NCCL communicator.
                        if shared:path.capture_global(spec_threshold_group)
                        path.force.fill_(rank==0)
                        try:
                            forced_packet=tensor_model_parallel_all_gather(path.run(test),dim=-1)
                            forced=merge_candidates(forced_packet,n,stride,tp,spec_k,path.spec_wire_cap,dtype=w.dtype)
                            forced_ok=forced is None and bool((forced_packet[:,0]!=1).all().item())
                        finally:path.force.zero_()
                        packet=tensor_model_parallel_all_gather(path.run(test),dim=-1).clone()
                        sparse=merge_candidates(packet,n,stride,tp,spec_k,path.spec_wire_cap,dtype=w.dtype)
                        rescue1=path.rescue_state.tolist() if hasattr(path,"rescue_state") else None
                        packet2=tensor_model_parallel_all_gather(path.run(probe),dim=-1)
                        sparse2=merge_candidates(packet2,n,stride,tp,spec_k,path.spec_wire_cap,dtype=w.dtype)
                        rescue2=path.rescue_state.tolist() if hasattr(path,"rescue_state") else None
                        valid1=sparse is not None and validate_sampling_projection(reference,sparse,spec_k,support_only=True)
                        valid2=sparse2 is not None and validate_sampling_projection(ref2,sparse2,spec_k,support_only=True)
                        # A sentinel is a safe fallback but is not qualification
                        # evidence. Do not report a legacy shape that never
                        # produced a complete packet as accelerated/ready.
                        correct=(forced_ok and
                            (sparse is None or valid1) and
                            (sparse2 is None or valid2) and (valid1 or valid2))
                        accepted=agree(correct,w.device)==tp
                        if not accepted or m>=64:
                            def detail(pk,sp,ok,ref):
                                invalid=(pk[:,::path.spec_wire_cap+1]!=1).sum(0).tolist()
                                return (f'invalid_sender={invalid}' if sp is None else
                                        'support/filter match' if ok else
                                        'native filter mismatch' if topk_equivalent(ref,sp,spec_k) else 'support/values mismatch')
                            print(f'[LightHead] TP2 speculative qualification M={m} rank={rank} route={attempt} '
                                  f'global_cutoff={shared} accepted={accepted} force_rejected={forced_ok} probe1={detail(packet,sparse,valid1,reference)} '
                                  f'probe2={detail(packet2,sparse2,valid2,ref2)} rescue1={rescue1} rescue2={rescue2}',flush=True)
                        if accepted:
                            if attempt:
                                if attempt is True:spec_direct_shapes.append(m)
                                spec_rescue_shapes[m]=path.rescue_sizes
                                if path.packet_trace is not None:path.packet_trace.zero_()
                            break
                        del path
                        if attempt:print(f'[LightHead] TP2 speculative M={m} row-local {attempt} global_cutoff={shared} qualification failed; trying next route',flush=True)
                    if not accepted:
                        b.close();missing.append(m);continue
                    if spec_compact and (sparse is not None or sparse2 is not None):
                        from .speculative_compact import PacketVerifier
                        # MTP startup probes can legitimately have cutoff/top-p ties. A fully
                        # validated packet can legitimately require the device
                        # Native sampler during a startup probe. Do not
                        # abandon GPU-only replay merely because that probe
                        # did not execute a compact draw. Independently exercise
                        # compact direct+rescue on deterministic logits.
                        recover_mtp=bool(mtp_target and spec_device_requested)
                        modes=('compact','compact_recovery','conservative_ties','native_packet') if recover_mtp else ('compact',)
                        for verifier_mode in modes:
                            problem=None;verifier=None
                            try:
                                verifier=PacketVerifier(m,n,stride,tp,spec_k,path.spec_wire_cap,w.device,
                                    bool(self.sampler.use_fp64_gumbel),dtype=w.dtype,
                                    conservative_ties=verifier_mode=='conservative_ties',
                                    native_packet_only=verifier_mode=='native_packet')
                            except Exception as exc:problem=str(exc)
                            if agree(verifier is not None,w.device)==tp:
                                try:
                                    checks=[];issues=[]
                                    for pk,ref,sp in ((packet,reference,sparse),(packet2,ref2,sparse2)):
                                        if sp is None:continue
                                        ok=verifier.qualify(pk,ref,allow_packet_fallback=verifier_mode!='compact')
                                        checks.append(ok)
                                        if not ok:issues.append(verifier.qualification_issue)
                                    qualified=bool(checks) and all(checks)
                                    if qualified and verifier_mode in ('compact_recovery','conservative_ties'):
                                        qualified=verifier.qualify_direct_probe()
                                        if not qualified:issues.append(verifier.qualification_issue or 'direct/forced synthetic probe failed')
                                    if not qualified:problem=str(issues)
                                except Exception as exc:problem=str(exc);qualified=False
                                if agree(qualified,w.device)==tp:
                                    spec_verifiers[m]=verifier
                                    if recover_mtp:
                                        print(f'[LightHead] TP2 {"BF16" if w.dtype==torch.bfloat16 else "FP16"} MTP verifier rank={rank} M={m} route={verifier_mode} qualified',flush=True)
                                    break
                            print(f'[LightHead] TP2 speculative M={m} compact verifier {verifier_mode} unavailable: {problem or "qualification failed on peer"}',flush=True)
                            del verifier
                        if m not in spec_verifiers:
                            print(f'[LightHead] TP2 speculative M={m} compact verifier unavailable: native packet sampler',flush=True)
                    # The common acceptance vote was already performed.
                    correct=True
                else:
                    path=LocalPath(h,x,sorted({seed,cap}),cap,cfg['seed_count'],stock,
                                   policy,rank=rank,dynamic=True,greedy_vocab_start=start,
                                   seed_rows=seed_rows)
                    path.force.fill_(rank==0)
                    try:
                        forced=merge_winners(tensor_model_parallel_all_gather(path.run(test),dim=-1),n,stride,tp)
                    finally:
                        path.force.zero_()
                    greedy=merge_winners(tensor_model_parallel_all_gather(path.run(test),dim=-1),n,stride,tp)
                    correct=forced is None and (greedy is None or torch.equal(greedy,reference.argmax(dim=1)))
                if agree(correct,w.device)!=tp:
                    b.close();missing.append(m);continue
                path.stats.zero_();paths[m]=path
                continue
            h.bind_native(b)
            dense_backends=None
            if explicit_dense_lt:
                from lighthead.native.lt_backend.native import qualify_explicit_full
                from .query_fallback import buckets
                good=False
                try:
                    gen=torch.Generator(device=w.device).manual_seed(94517+m)
                    dense_probes=(torch.randn((m,d),device=w.device,dtype=w.dtype,generator=gen)*.125,
                                  torch.randn((m,d),device=w.device,dtype=w.dtype,generator=gen))
                    good=qualify_explicit_full(b,h.w,dense_probes)
                except (RuntimeError,ValueError):good=False
                if agree(good,w.device)==tp:explicit_full_backends[m]=b
                dense_backends={q:explicit_full_backends[q] for q in buckets(m) if q in explicit_full_backends}
                print(f'[LightHead] TP2 explicit dense local rank={rank} M={m} lt={sorted(dense_backends)} torch={sorted(set(buckets(m))-set(dense_backends))}',flush=True)
            if startup_cut=='native':
                native_only_shapes.append(m)
                continue
            if query_fallback:
                from .query_optimized import OptimizedQueryFallbackPath
                path=OptimizedQueryFallbackPath(h,x,sorted({seed,cap}),cap,cfg['seed_count'],stock,rank=rank,dynamic=dynamic,profile=profile,query_mode=query_mode,seed_mode=seed_mode,dense_backends=dense_backends,dense_topk_triton=use_dense_topk)
            else:
                path=LocalPath(h,x,sorted({seed,cap}),cap,cfg['seed_count'],stock,cfg['policy'],rank=rank,graph=False,dynamic=dynamic)
            sampler=DeferredSampler(m,n,path.packet_cap,w.device,opt['k'],opt['p'],opt['temperature'],self.sampler.use_fp64_gumbel,sync_rows=m,graph=False,sync_allow_pad=True,dynamic=dynamic,query_fallback=query_fallback,dtype=w.dtype,softcap=softcap)
            if query_fallback and dynamic:
                # A tie contract is a graph constant; negotiate it before
                # capture so neither rank can sample a different support.
                vote=torch.tensor([sampler.native_tie_policy],device=w.device,dtype=torch.int32)
                peers=[torch.empty_like(vote) for _ in range(tp)]
                dist.all_gather(peers,vote,group=get_tp_group().device_group)
                policies=[int(p.item()) for p in peers]
                sampler.native_tie_policy=policies[0] if len(set(policies))==1 else 2
                if m==shape_ms[0] or len(set(policies))!=1:
                    print(f'[LightHead] TP2 native sampler tie policy={sampler.native_tie_policy} M={m}',flush=True)
            samplers[m]=sampler
            can_pad=pad_m and m>1 and m-1 not in paths
            collective=CollectiveHeadGraph(path,sampler,state['graph_group'],profile=profile,padding=can_pad,skip_padding_rows=skip_padding_rows and can_pad,capture=startup_cut!='warmup',
                diagnostic_no_collectives=startup_cut in ('single_replay_local','single_replay_no_if','single_replay_empty_if','single_replay_keep_tiled','single_replay_keep_dense','single_replay_keep_sampler','single_replay_keep_dense_gemm','single_replay_keep_dense_post','single_replay_keep_dense_no_topk') and not paths,
                diagnostic_conditional=({'single_replay_no_if':'omit','single_replay_empty_if':'empty','single_replay_keep_tiled':'keep_tiled','single_replay_keep_dense':'keep_dense','single_replay_keep_sampler':'keep_sampler','single_replay_keep_dense_gemm':'keep_dense_gemm','single_replay_keep_dense_post':'keep_dense_post','single_replay_keep_dense_no_topk':'keep_dense_no_topk'}.get(startup_cut,'real') if not paths else 'real'))
            # Partial replay controls are Stock-only; both ranks follow the
            # same qualified shape order and retain all captured graphs.
            if startup_cut in ('single_replay','single_replay_local','single_replay_no_if','single_replay_empty_if','single_replay_keep_tiled','single_replay_keep_dense','single_replay_keep_sampler','single_replay_keep_dense_gemm','single_replay_keep_dense_post','single_replay_keep_dense_no_topk','single_replay_side'):
                if not paths:
                    if startup_cut=='single_replay_side':
                        from lighthead.integration.graph_runtime.lifecycle import warmup_stream
                        with warmup_stream(w.device):
                            collective.startup_check(test,rank,phase="bypass")
                    else:collective.startup_check(test,rank,phase="bypass")
                    print(f'[LightHead] TP2 replay control rank={rank} M={m} stage={startup_cut}; local={collective.diagnostic_no_collectives}',flush=True)
            elif startup_cut=='bypass_replayed':collective.startup_check(test,rank,phase="bypass")
            elif startup_cut=='forced_replayed':collective.startup_check(test,rank,phase="forced")
            elif startup_cut not in ('warmup','captured'):collective.startup_check(test,rank)
            state['collective_graphs'][m]=collective
            state['meta']['collective_graph_captured']=startup_cut!='warmup'
            snapshot('shape_ready',m=m,collective_graph=not spec_target)
            path.stats.zero_();paths[m]=path;shapes[str(m)]=dict(cap=cap,packet_cap=path.packet_cap,seed_cap=seed,qualification=q,audited=0,sparse=0,global_fast=0,global_fallback=0,sparse_global_fast=0,both_sparse_global_fast=0,union_sum=0,union_max=0)
        if startup_cut=='native':return finish_cut('native',native_only_shapes,head=h,lib=lib,scratch=scratch)
        if not paths:
            state['disabled']=True;state['meta']['startup_rejection']='no common Native-qualified shape';print(f'[LightHead] TP{tp} Stock only: no common Native-qualified shape',flush=True);save();return result
        if spec_target:
            if spec_k is not None:
                compact_dispatch=set(range(1,max(paths)+1))
                spec_dispatch=qualify_distributed_padding_sampling(paths,stock,self.model_state.compute_sample_logits,
                    tensor_model_parallel_all_gather,agree,n,stride,tp,spec_k,padding=pad_m,
                    verifiers=spec_verifiers,compact_dispatch=compact_dispatch)
                compact_dispatch={m for m in compact_dispatch if spec_dispatch.get(m) in spec_verifiers}
                global_q=sorted(q for q,path in paths.items() if getattr(path,'global_threshold',False))
                if use_dense_topk:
                    selected=sorted(q for q,path in paths.items() if q in spec_dispatch.values() and getattr(path,'dense_topk_triton',False) and path.n>path.spec_wire_cap)
                    common=agree(bool(selected),w.device)==tp
                    if not common:raise RuntimeError('TP2 spec Triton dense Top-k did not qualify any optimized local path')
                    print(f'[LightHead] TP2 spec Triton dense Top-k rank={rank} ready M={selected}',flush=True)
                global_actual=sorted(m for m,q in spec_dispatch.items() if q in global_q)
                print(f'[LightHead] TP2 speculative global cutoff rank={rank} ready Q={global_q} actual M={global_actual}',flush=True)
                state['meta']['speculative_global_cutoff_shapes']=global_q
                state['meta']['speculative_global_cutoff_actual_m']=global_actual
                spec_device_fallbacks={};spec_device_stats=None
                if spec_device_requested:
                    compatible_device=(w.dtype in (torch.float16,torch.bfloat16) and softcap is None and n==tp*stride
                        and tp==2 and not self.sampler.use_flashinfer and not self.sampler.use_xpu_sampler
                        and self.batch_sharder is None and spec_compact
                        and os.getenv('LIGHTHEAD_TP2_SPEC_TIMING')!='1')
                    if agree(compatible_device,w.device)==tp and recovery_memory_ok(rows=max(paths),speculative=True):
                        from .speculative_device import build_spec_device_fallbacks
                        spec_device_fallbacks,spec_device_stats=build_spec_device_fallbacks(
                            w,rank,get_tp_group().device_group,spec_dispatch,paths,spec_verifiers,
                            compact_dispatch,self.model_state.compute_sample_logits,agree)
                    else:print(f'[LightHead] TP2 spec device fallback rank={rank} unavailable: compatibility or memory admission rejected (standard one-hot FP16/BF16 compact verifier required)',flush=True)
                    if spec_device_fallbacks:
                        state['device_policy']=Policy(opt['k'],opt['p'],opt['temperature'],dynamic=True,
                            allow_mixed=True,max_k=spec_k,positive_temp_only=True,allow_speculative=True,
                            temperature_range=(2.**-20,2.**20) if w.dtype==torch.bfloat16 else None)
                        state['device_schedule']=0
                verification=DistributedStochasticProjection(paths,scratch,state['counts'],tensor_model_parallel_all_gather,
                    n,stride,tp,self.speculator,spec_k,dispatch=spec_dispatch,verifiers=spec_verifiers,
                    compact_dispatch=compact_dispatch,timing=os.getenv('LIGHTHEAD_TP2_SPEC_TIMING')=='1',
                    device_fallbacks=spec_device_fallbacks,device_stats=spec_device_stats)
                print(f'[LightHead] TP2 speculative target_sampling row-local M={sorted(spec_rescue_shapes)}; direct M={spec_direct_shapes}; local rescue Q={spec_rescue_shapes}; compact M={sorted(spec_verifiers)}; compact actual M={sorted(compact_dispatch)}; sampler rescue Q={dict((m,v.rescue_sizes) for m,v in spec_verifiers.items())}',flush=True)
                role='target_sampling'
            else:
                spec_dispatch=qualify_distributed_padding(paths,stock,self.model_state.compute_sample_logits,
                    tensor_model_parallel_all_gather,agree,n,stride,tp,padding=pad_m)
                verification=DistributedGreedyProjection(paths,scratch,state['counts'],tensor_model_parallel_all_gather,n,stride,tp,self.speculator,dispatch=spec_dispatch)
                role='target' 
            state.update(verification=verification,paths=paths)
            # Draft owns separate scratch and only intercepts greedy EAGLE3.
            # Do not alter stochastic target admission or sampling parameters.
            if tp==2 and os.getenv('LIGHTHEAD_SPEC_DRAFT','1')=='1':
                from .speculative_draft import prepare_tp2_draft
                state['draft_projection']=prepare_tp2_draft(self,spec,cfg,rank,agree,old_apply,tensor_model_parallel_all_gather)
            torch.cuda.synchronize(w.device)
            extra=max(torch.cuda.memory_allocated(w.device)-before,torch.cuda.memory_reserved(w.device)-reserved)
            if isinstance(getattr(self,'model_memory_usage',None),(int,float)):self.model_memory_usage+=extra
            state['meta'].update(ready=True,additional_bytes=extra,speculative_target_shapes=sorted(paths),speculative_target_dispatch_m={str(m):q for m,q in spec_dispatch.items()},speculative_target_sampling_k=spec_k)
            print(f'[LightHead] TP{tp} speculative {role} rank={rank} padding qualified={[(m,q) for m,q in spec_dispatch.items() if m!=q]}',flush=True)
            print(f'[LightHead] TP{tp} speculative {role} rank={rank} ready M={sorted(paths)}',flush=True)
            from lighthead.integration.vllm.speculative import draft_enabled
            requested=set(startup_shapes)
            dev_shapes=set(verification.device_fallbacks) if spec_k is not None else set()
            missing=sorted(requested-(dev_shapes if spec_device_requested else set(spec_dispatch)))
            dp=state.get('draft_projection')
            draft_requested=draft_enabled(spec,tp=tp)
            draft_shapes=sorted(dp.native) if dp is not None else []
            degraded=bool(missing) or (draft_requested and not draft_shapes)
            if rank==0:
                print(f'[LightHead] {"WARNING: degraded" if degraded else "ready"} speculative startup summary TP{tp}: target={sorted(paths)} device M={sorted(dev_shapes)} missing requested M={missing}; draft={draft_shapes if draft_requested else "Native by design"}',flush=True)
            return result
        if startup_cut in ('warmup','captured','single_replay','single_replay_local','single_replay_no_if','single_replay_empty_if','single_replay_keep_tiled','single_replay_keep_dense','single_replay_keep_sampler','single_replay_keep_dense_gemm','single_replay_keep_dense_post','single_replay_keep_dense_no_topk','single_replay_side','bypass_replayed','forced_replayed','replayed'):
            return finish_cut(startup_cut,paths,head=h,lib=lib,paths=paths,samplers=samplers,stock=stock)
        # Exhaustive binary16 order check on the full global sampler width.
        temp_cases=qualify_temperature(opt['temperature'],n,w.device,dtype=w.dtype)
        dispatch=dispatch_shapes(paths,padding=pad_m)
        if startup_cut=='collective':return finish_cut('collective',paths,head=h,lib=lib,paths=paths,samplers=samplers,dispatch=dispatch,stock=stock)
        device_fallbacks={}
        if device_fallback_requested:
            # BF16 and reviewed native softcap use the same actual-M
            # replicated fallback with bitwise startup qualification.
            # Unsupported models retain the original host path.
            compatible_device=(w.dtype in (torch.float16,torch.bfloat16) and n==tp*stride
                               and tp==2 and not self.sampler.use_flashinfer and not self.sampler.use_xpu_sampler)
            if agree(compatible_device,w.device)==tp and recovery_memory_ok(rows=max(paths),softcap=softcap is not None):
                from .device_fallback import build_device_fallbacks
                device_fallbacks=build_device_fallbacks(w,rank,get_tp_group().device_group,
                    dispatch,state['collective_graphs'],self.model_state.compute_sample_logits,agree,softcap=softcap,full_backends=explicit_full_backends)
            else:print(f'[LightHead] TP2 device fallback rank={rank} unavailable: compatibility or memory admission rejected (ordinary aligned native FP16/BF16 sampler required)',flush=True)
        torch.cuda.synchronize(w.device);extra=max(torch.cuda.memory_allocated(w.device)-before,torch.cuda.memory_reserved(w.device)-reserved)
        if isinstance(getattr(self,'model_memory_usage',None),(int,float)):self.model_memory_usage+=extra
        state.update(paths=paths,samplers=samplers,shapes=shapes,stock=stock,head=h,lib=lib,n=n,s=s,softcap=softcap,dispatch=dispatch,device_fallbacks=device_fallbacks)
        state['meta']['device_fallback_m']=sorted(device_fallbacks)
        state['device_event']=torch.cuda.Event() if device_fallbacks else None
        state['device_last_stream']=None
        if device_fallbacks:
            state['device_policy']=Policy(opt['k'],opt['p'],opt['temperature'],dynamic=True,allow_mixed=True,max_k=cfg['seed_count'],positive_temp_only=True,
                temperature_range=(2.**-20,2.**20) if w.dtype==torch.bfloat16 else None)
            state['device_schedule']=0
            if rank==0 and os.getenv('LIGHTHEAD_TP2_DEVICE_COVERAGE')=='1':
                from .speculative_diagnostics import AsyncIntSnapshots
                ring=AsyncIntSnapshots(capacity=8,width=8)
                if ring.prepare():state['device_coverage_snapshots']=ring
        state['meta']['dispatch_m']={str(m):b for m,b in state['dispatch'].items()}
        state['meta'].update(ready=True,local_n=s,padded_n=padded,hidden_size=h.d,coarse_hidden_size=getattr(h,'coarse_d',h.d),additional_bytes=extra,additional_allocated_bytes=torch.cuda.memory_allocated(w.device)-before,additional_reserved_bytes=torch.cuda.memory_reserved(w.device)-reserved,shared_workspace=scratch is not None,shared_workspace_bytes=scratch.bytes if scratch is not None else 0,temperature_cases=temp_cases,profiler_qualification=False,isolated_qualification=True,caps={str(m):p.cap for m,p in paths.items()},tuned_configs=configs,strategy=cfg.get('strategy'),packet_caps={str(m):p.packet_cap for m,p in paths.items()},packet_bytes={str(m):16*m*(p.packet_cap+4) for m,p in paths.items()},sync_contract=state.get('sync_contract'),normal_collectives=2 if global_threshold else 1,normal_host_decisions=1,device_fallback_host_decisions=0 if device_fallbacks else None);
        state['meta'].update(dtype=str(w.dtype),softcap=softcap.cap if softcap is not None else None)
        state['meta']['tp2_query_fallback']=query_fallback
        if query_fallback:
            state['meta'].update(query_fallback_contract='relaxed_native16_and_cutoff_ties',tp2_query_mode=query_mode,tp2_seed_mode=seed_mode,tp2_query_shadow=query_shadow)
            state['meta']['global_threshold']=global_threshold
            state['meta'].update(query_tile=next(iter(paths.values())).tile,query_short_tile=next(iter(paths.values())).short_tile)
        state['meta']['collective_graph_shapes']=sorted(state['collective_graphs'])
        state['meta'].update(cache_hit_ms=hits,profiled_ms=profiled,missing_cache_ms=missing,tp2_capacity_policy=cfg.get('tp2_capacity_policy','reference'),tp2_capacity_override=cfg.get('tp2_capacity_override',0),asset_source='legacy_rank_assets' if cfg.get('tp2_assets_override') else 'runtime_weights')
        print(f'[LightHead] TP2 rank={rank} ready M={sorted(paths)}; Native hits={hits}; fresh={profiled}; mixed_prefill={mixed_prefill}; padding={pad_m}; skip_padding_rows={skip_padding_rows}; no E2E audit',flush=True)
        snapshot('head_ready',qualified_ms=sorted(paths),cache_hit_ms=hits,fresh_ms=profiled)
        save();return result
    @functools.wraps(old_load)
    @torch.inference_mode()
    def load(self,*a,**kw):
        if late_init:
            from .late_init import fixed_kv_bytes
            fixed_kv_bytes(self)
            if self.model_config.dtype==torch.bfloat16 and os.getenv('LIGHTHEAD_EXPERIMENTAL_BF16_STOCK_PRECISION')!='1':
                raise RuntimeError('TP2 late BF16 init requires Stock precision policy')
        result=old_load(self,*a,**kw)
        if late_init:
            pending_init['runner']=self
            print(f'[LightHead] TP2 late init rank={get_tensor_model_parallel_rank()} deferred until model capture',flush=True)
            return result
        return initialize_loaded(self,result)
    def initialize_after_capture(self):
        if startup_cut:
            initialize_loaded(self,None)
            if state.get('startup_cut_reached')!=startup_cut:raise RuntimeError('requested startup cut not reached')
            return state['startup_cut_shapes']
        if not release_initialized:
            initialize_loaded(self,None)
            return tuple(state.get('device_fallbacks',{}))
        from .late_init import release_initialized_head
        from . import memory_audit
        base=torch.cuda.memory_allocated(self.device)
        baseline=memory_audit.begin(torch,self.device)
        try:
            initialize_loaded(self,None)
            shapes=release_initialized_head(state,torch,self.device,base)
            memory_audit.finish(torch,self.device,baseline,os.environ['LIGHTHEAD_DECODE_PROFILE_DIR'],state['rank'])
            return shapes
        finally:memory_audit.stop(torch,self.device)
    @functools.wraps(old_execute)
    def execute(self,*a,**kw):
        if startup_diag is not None and self is state['runner']:
            startup_diag.model_execute_calls+=1
        state['m']=state['policy'].update(a[0] if a else kw['scheduler_output']) if (not dynamic or profile) and self is state['runner'] and (mode!='stock' or profile) else 0
        if self is state['runner'] and state.get('device_policy') is not None:
            # SchedulerOutput is replicated across TP workers. Request
            # admission never depends on a rank-local GPU predicate.
            state['device_schedule']=state['device_policy'].update(a[0] if a else kw['scheduler_output'])
        try:return old_execute(self,*a,**kw)
        except BaseException:state['m']=0;state['device_schedule']=0;raise
    def serving_report(m):
        from .serving_diagnostics import report
        report(state,m,timing=serving_timing)
    def make_sampler_result(s,ib,token):
        num_sampled,num_rejected=get_num_sampled_and_rejected(ib.seq_lens.new_ones(ib.num_reqs),ib.seq_lens,ib.cu_num_logits,ib.idx_mapping,s.req_states.prefill_len.gpu)
        result=SamplerOutput(sampled_token_ids=token.view(-1,1),logprobs_tensors=None,num_nans=None,num_sampled=num_sampled,num_rejected=num_rejected,sampling_mask_tensors=None)
        return result,num_sampled,num_rejected
    def shadow_sample(self,s,x,args,token,m):
        # Compare the same selected hidden rows and actual request
        # metadata against the installed native sampler on both ranks.
        # No fixed-reference sampler or offline diagnostics override.
        ref=self.model_state.compute_sample_logits(x)
        ref_token,_=old_sample(s,ref.clone(),*args,return_logprobs=False)
        actual=token.reshape(-1).long();native_token=ref_token.reshape(-1).long()
        vote=torch.stack((actual,native_token))
        peers=[torch.empty_like(vote) for _ in range(2)]
        dist.all_gather(peers,vote,group=get_tp_group().device_group)
        a,b=peers
        ref_bad=a[1]!=b[1];actual_bad=a[0]!=b[0]
        diff=(a[0]!=a[1])|(b[0]!=b[1])|ref_bad|actual_bad
        mismatch,ref_rank_bad,actual_rank_bad=torch.stack((diff.sum(),ref_bad.sum(),actual_bad.sum())).tolist()
        for key,value in (('serving_shadow_checked_rows',m),('serving_shadow_mismatch_rows',mismatch),
                          ('serving_shadow_ref_rank_bad',ref_rank_bad),('serving_shadow_actual_rank_bad',actual_rank_bad)):
            state['counts'][key]+=value
        state['counts']['serving_shadow_steps']+=1
        c=state['counts']
        if state['rank']==0 and (c['serving_shadow_steps']==1 or c['serving_shadow_steps']%32==0 or mismatch):
            print(f'[LightHead] TP2 serving shadow checked={c["serving_shadow_checked_rows"]} '
                  f'mismatch={c["serving_shadow_mismatch_rows"]} '
                  f'ref_rank_bad={c["serving_shadow_ref_rank_bad"]} actual_rank_bad={c["serving_shadow_actual_rank_bad"]}',flush=True)
        if mismatch:token=ref_token
        return token
    @functools.wraps(old_runner)
    @torch.inference_mode()
    def runner(self,hidden_states,input_batch,grammar_output):
        m=state['m'];state['m']=0;ib=input_batch
        device_schedule=state.pop('device_schedule',0)
        if self is not state['runner'] or state.get('disabled') or torch.cuda.is_current_stream_capturing():return old_runner(self,hidden_states,ib,grammar_output)
        if initialized_stock:
            # Diagnostic: keep initialized LH resources, model graph and CPU policy,
            # but run the original sampler on BOTH ranks for every inference step.
            if not state.get('initialized_stock_reported'):
                state['initialized_stock_reported']=True
                if startup_cut:
                    print(f"[LightHead] TP2 startup cut rank={state['rank']} active={state.get('startup_cut_reached')}; Native sampler only",flush=True)
                else:
                    print(f"[LightHead] TP2 initialized Stock rank={state['rank']} ready M={sorted(state.get('released_device_shapes',state.get('device_fallbacks',{})))}; Native sampler only",flush=True)
            return old_runner(self,hidden_states,ib,grammar_output)
        if mode=='stock':
            if profile and m in ms:
                from .profiling import profile_stock
                result=profile_stock(state,m,lambda:old_runner(self,hidden_states,ib,grammar_output))
                return result
            return old_runner(self,hidden_states,ib,grammar_output)
        # Scheduler metadata and logits-row shape are replicated across TP
        # ranks. Resolve the same qualified graph bucket on each rank; local eligibility
        # still only sets the disabled header in the existing collective.
        m,mixed=resolve_sampling_rows(m,ib,dynamic=dynamic)
        if mixed:state['counts'][f'mixed_prefill_seen_m{m}']+=1
        verification=state['verification']
        if verification is not None:
            sampling_k=getattr(verification,'sampling_k',None)
            reason=verification_issue(self,self.sampler,ib,grammar_output,m,verification.paths,target_vocab=verification.vocab,
                                      dispatch=verification.dispatch,sampling_k=sampling_k)
            if sampling_k is not None:
                # Every rank with a common dispatch bucket sends its packet,
                # including locally ineligible ranks (sentinel). Never send a
                # peer into a different collective when processor state differs.
                if reason is not None and state['rank']==0:
                    log_spec_bypass(state['counts'],'target_sampling',m,reason,prefix=f"TP{state['meta']['tp']}")
                # The number of draft tokens is replicated scheduler metadata.
                # There is no speculative verification on an empty draft step.
                # Avoid a sentinel collective for this common native bypass.
                if not ib.num_draft_tokens:return old_runner(self,hidden_states,ib,grammar_output)
                # The replicated SchedulerOutput proves that every request
                # has supported stochastic parameters. A device route must
                # not independently branch on a rank-local GPU predicate.
                spec_device=(m in verification.device_fallbacks and
                    device_schedule in (ib.num_reqs,MIXED_SCHEDULE) and device_schedule!=0
                    and grammar_output is None and ib.num_reqs+ib.num_draft_tokens==m
                    and getattr(self.speculator,'draft_logits',None) is None)
                if spec_device and reason is not None:
                    raise RuntimeError('TP2 spec device fallback: replicated sampler contract violated: '+reason)
                if spec_device_requested and not cfg.get('bf16_mtp_target'):
                    from .speculative import record_spec_device_route
                    record_spec_device_route(state['counts'],m,spec_device,state['rank'])
                if spec_device_requested and cfg.get('bf16_mtp_target'):
                    # Include *all* actual verification rows, even unsupported
                    # M. Do not make the device replay denominator look better
                    # by excluding the original Stock bypass.
                    from .speculative import record_bf16_mtp_route
                    record_bf16_mtp_route(state['counts'],m,spec_device,state['rank'])
                    if not spec_device:
                        # No rank-local sampling/decision readback. Both ranks
                        # share the qualified map and scheduler admission.
                        return old_runner(self,hidden_states,ib,grammar_output)
                if m in verification.dispatch:
                    if spec_device_requested and not spec_device:
                        key=f'spec_device_host_steps_m{m}'
                        state['counts'][key]+=1
                        if state['rank']==0 and state['counts'][key]==1:
                            print(f'[LightHead] TP2 spec device fallback host path M={m} qualified={m in verification.device_fallbacks} schedule={device_schedule} reason={reason}',flush=True)
                    sample_hidden=hidden_states[ib.logits_indices] if reason is None else None
                    logits=verification.project(sample_hidden,rows=m,runner=self,batch=ib,device=spec_device)
                    if isinstance(logits,DistributedCompactOutput):
                        from lighthead.integration.vllm.spec_compact_assembly import assemble
                        verifier=logits.verifier
                        probe=logits.profile_probe
                        if probe:probe.mark('assembly_start')
                        result=assemble(verifier,ib,self.sampler,self.rejection_sampler.num_speculative_steps)
                        if probe:probe.mark('assembly_end')
                        if os.getenv('LIGHTHEAD_SPEC_TARGET_SHADOW')=='1':
                            # For the GPU-native branch, compare the actual
                            # recovered full/packet logits and native result.
                            if logits.device_fallback is not None and logits.status!=1:
                                raw=logits.device_fallback.raw
                                # Compare the ACTUAL bucket-filtered FP32
                                # tensor, not a recomputation at actual M.
                                def actual_filter(native):
                                    return logits.device_fallback.bucket.filtered[:m]
                            else:
                                raw=verifier.materialize_rows()[:m]
                                def actual_filter(native):
                                    actual=verifier.materialize_rows(filtered=True)[:m]
                                    return torch.where(verifier.certain[:m,None],actual,native)
                            checked=native_verify(self,raw,ib,sample_hidden,state['counts'],shadow_agree=agree,
                                result_override=result,filtered_override=actual_filter,profile_probe=probe)
                            verification.mark_stream(hidden_states.device)
                            return checked
                        verification.mark_stream(hidden_states.device)
                        return result,result.num_sampled,result.num_rejected
                    if logits is not None:
                        checked=native_verify(self,logits,ib,sample_hidden,state['counts'],shadow_agree=agree)
                        verification.mark_stream(hidden_states.device)
                        return checked
                    verification.mark_stream(hidden_states.device)
            elif reason is None:
                tokens = verification.project(hidden_states[ib.logits_indices])
                if tokens is not None:
                    result = sample_target(tokens,ib,self.sampler,self.rejection_sampler.num_speculative_steps)
                    return result,result.num_sampled,result.num_rejected
            elif state['rank']==0:log_spec_bypass(state['counts'],'target',m,reason,prefix=f"TP{state['meta']['tp']}")
            return old_runner(self,hidden_states,ib,grammar_output)
        if cfg.get('speculative_runtime'):
            return old_runner(self,hidden_states,ib,grammar_output)
        # Unwaited graph outputs live in static buffers. CPU may queue
        # the next step immediately, so keep all graph/scratch reuse
        # stream-ordered even if vLLM changes its active stream.
        if state.get('device_last_stream') is not None:
            stream=torch.cuda.current_stream(hidden_states.device)
            if stream!=state['device_last_stream']:
                stream.wait_event(state['device_event'])
        if device_fallback_requested:
            state['counts']['device_total_steps']+=1
            state['counts']['device_total_rows']+=m
        if serving_diag:
            state['counts'][f'serving_seen_m{m}']+=1
        bucket=state['dispatch'].get(m);p=state['paths'].get(bucket);h=hidden_states;s=self.sampler
        # Sampling rows before vLLM's batch sharder are replicated across TP ranks.
        # Path availability was negotiated at startup.
        if dynamic and p is None:
            state['counts'][f'bypass_m{m}']+=1
            if serving_diag:serving_report(m)
            return old_runner(self,h,ib,grammar_output)
        inds=ib.logits_indices;mapping=ib.expanded_idx_mapping;seeds=s.sampling_states.seeds.gpu;positions=ib.positions
        # Admission depends on vLLM's replicated scheduler/request metadata,
        # never GPU predicate values or rank-local tensor addresses.
        common_admitted=(p is not None and bool(s.use_fp64_gumbel)==state['samplers'][bucket].fp64 and
            allowed(s,ib,grammar_output,self,opt,mod.Sampler,m,(p.seed_count if query_fallback else p.cap) if dynamic else None))
        local_layout=(p is not None and h.ndim==2 and h.shape[-1]==p.d and h.dtype==p.x.dtype and h.device==p.x.device and inds.numel()==m and mapping.numel()==m and h.is_contiguous() and all(z.ndim==1 and z.is_contiguous() and z.device==h.device and z.dtype in (torch.int32,torch.int64) for z in (inds,mapping,seeds,positions)))
        eligible=common_admitted and local_layout
        from .sync_wire import payload
        # Replicated TP scheduling selects the same graph even when one rank
        # is locally ineligible. Its packet then asks both ranks to bypass.
        selected=select_graph(m,state['collective_graphs'],state['dispatch'])
        collective=state['collective_graphs'][selected]
        # In the opt-in device route, both ranks choose the common actual-M
        # graph using replicated CPU sampler metadata. No local GPU result
        # controls collective ordering. The original path remains available
        # for unsupported request processors, shapes, or greedy requests.
        device_path=state.get('device_fallbacks',{}).get(m)
        device_admitted=(device_path is not None and device_schedule in (m,MIXED_SCHEDULE)
            and m>0 and ib.num_reqs==m and not ib.num_draft_tokens
            and grammar_output is None and len(ib.idx_mapping_np)==m and not serving_timing)
        if device_admitted:
            # All rank-local checks are assertions, not independent mode
            # selections: an invariant violation aborts instead of having
            # one rank enqueue Native NCCL while the other returns a token.
            if not eligible:
                raise RuntimeError('TP2 device fallback: replicated request violated the qualified sampler/layout contract')
            collective.replay(True,h,inds,seeds,mapping,positions,states=s.sampling_states,wait=False)
            c=state['counts']
            # Untimed real-hidden-state test of the late Native GPU branch,
            # even when the normal run happens not to need a fallback.
            forced_shadow=serving_shadow and c['device_replay_steps']%32==0
            if forced_shadow:collective.readback[1:2].fill_(4)
            device_path.replay()
            token=collective.sampler.token[:m].clone()
            c['device_replay_steps']+=1;c['device_replay_rows']+=m
            if state['rank']==0 and (c['device_replay_steps']==1 or c['device_replay_steps']%128==0):
                print(f'[LightHead] TP2 device fallback replay M={m} Q={selected}; no CPU decision readback steps={c["device_replay_steps"]}/{c["device_total_steps"]} rows={c["device_replay_rows"]}/{c["device_total_rows"]}',flush=True)
            coverage=state.get('device_coverage_snapshots')
            if coverage is not None:
                coverage.poll()
                if c['device_replay_steps']==1 or c['device_replay_steps']%16==0:
                    def report_coverage(v,m=m):
                        ok=v[0]==1 and v[1]==0
                        primary,rescue,dense,retry=v[4:8] if ok else (0,0,0,0)
                        c['coverage_steps']+=1;c['coverage_rows']+=m
                        c['coverage_primary']+=primary;c['coverage_rescue']+=rescue
                        c['coverage_dense']+=dense;c['coverage_retry']+=retry
                        c['coverage_stock']+=0 if ok else m
                        print(f'[LightHead] TP2 ordinary device coverage steps={c["coverage_steps"]} rows={c["coverage_rows"]} primary={c["coverage_primary"]} sparse_rescue={c["coverage_rescue"]} dense_rescue={c["coverage_dense"]} sampler_rescue={c["coverage_retry"]} stock={c["coverage_stock"]} dropped={coverage.dropped}',flush=True)
                    coverage.submit(collective.readback,report_coverage)
            if serving_shadow:
                # Diagnostic-only readback; validate the actual final output
                # whether the GPU used the primary or replicated Native path.
                ready,route=collective.readback[:2].tolist()
                c['device_shadow_fallback_steps']+=int(not ready or route!=0)
                c['device_shadow_fallback_rows']+=m*int(not ready or route!=0)
                c['device_shadow_forced_steps']+=int(forced_shadow)
                pos=positions[inds]
                args=(ib.expanded_idx_mapping,ib.idx_mapping,ib.idx_mapping_np,pos,ib.input_ids[inds],ib.expanded_local_pos,ib.seq_lens_cpu_upper_bound.numpy())
                token=shadow_sample(self,s,hidden_states[inds],args,token,m)
                if state['rank']==0 and (c['device_replay_steps']==1 or c['device_replay_steps']%32==0):
                    print(f'[LightHead] TP2 device shadow steps={c["device_replay_steps"]} rows={c["device_replay_rows"]} fallback_steps={c["device_shadow_fallback_steps"]} fallback_rows={c["device_shadow_fallback_rows"]} forced_steps={c["device_shadow_forced_steps"]}',flush=True)
            result=make_sampler_result(s,ib,token)
            stream=torch.cuda.current_stream(hidden_states.device)
            state['device_event'].record(stream)
            state['device_last_stream']=stream
            return result
        if device_fallback_requested:
            key=f'device_host_steps_m{m}';state['counts'][key]+=1
            if state['rank']==0 and state['counts'][key]==1:
                print(f'[LightHead] TP2 device fallback host path M={m} qualified={device_path is not None} schedule={device_schedule} requests={ib.num_reqs} grammar={grammar_output is not None}',flush=True)
        ready,route,local_sparse,union=collective.replay(eligible,h,inds,seeds,mapping,positions,states=s.sampling_states if dynamic else None)
        if profile and mode=='speed' and ready:
            from .profiling import add_sample
            profile_route=route
            if query_fallback and route==0:
                _,rescued,dense,_=collective.last_row_counts
                profile_route='query_dense' if dense else 'query_sparse_rescue' if rescued else 0
            add_sample(state,m,collective.last_profile,profile_route)
        if serving_timing and not ready:
            from .profiling import add_sample
            add_sample(state,m,collective.last_profile,'bypass')
        state['counts']['head_graph_replays']+=1
        state['counts']['wire_collectives']+=1
        if global_threshold:state['counts']['threshold_collectives']+=1
        if ready:
            if not eligible:raise RuntimeError('disabled rank cannot receive ready graph header')
            p=collective.path;sampler=collective.sampler;x=p.x[:m]
            gathered_sync=collective.packet_for_audit() if query_shadow else None;token=sampler.token[:m].clone()
            if state.get('device_event') is not None:
                stream=torch.cuda.current_stream(hidden_states.device)
                state['device_event'].record(stream)
                state['device_last_stream']=stream
        state['counts']['host_decisions']+=1
        if not ready:
            state['counts']['bypass']+=1;state['counts'][f'bypass_m{m}']+=1
            if mixed:state['counts'][f'mixed_prefill_bypass_m{m}']+=1
            if serving_diag:serving_report(m)
            return old_runner(self,hidden_states,ib,grammar_output)
        fallback=route!=0
        sparse_ranks=2 if not fallback else 0;cert_votes=2 if not fallback else 0;native_votes=0
        pos=positions[inds] if fallback or query_shadow or serving_shadow else None
        stats=state['shapes'].setdefault(str(m),dict(global_fast=0,global_fallback=0,sparse=0,both_sparse_global_fast=0,union_sum=0,union_max=0))
        if mode=='speed':
            stats['local_steps']=stats.get('local_steps',0)+1;stats['sparse']+=int(local_sparse==1)
            if union>=0:
                stats['union_sum']+=union;stats['union_measured_steps']=stats.get('union_measured_steps',0)+1
        stats=state['shapes'][str(m)];state['counts']['attempted']+=1
        if mixed:state['counts'][f'mixed_prefill_attempted_m{m}']+=1
        if bucket!=m:
            state['counts'][f'padded_steps_m{m}']+=1
            state['counts'][f'padding_rows_m{m}']+=bucket-m
            if skip_padding_rows:state['counts'][f'skipped_padding_rows_m{m}']+=bucket-m
        args=(ib.expanded_idx_mapping,ib.idx_mapping,ib.idx_mapping_np,pos,ib.input_ids[inds],ib.expanded_local_pos,ib.seq_lens_cpu_upper_bound.numpy()) if fallback or query_shadow or serving_shadow else None
        ref=None;filtered=None
        name=f'timed_sampler_route{route}';stats[name]=stats.get(name,0)+1
        if fallback:
            stats['global_fallback']+=1
        else:
            stats['global_fast']+=1;stats['both_sparse_global_fast']+=int(sparse_ranks==2);stats['compact_certified']=stats.get('compact_certified',0)+int(cert_votes==2);stats['candidate_native']=stats.get('candidate_native',0)+int(native_votes==2)
        if query_fallback:
            # Both ranks decoded identical row statuses from the one gather.
            # A late malformed packet still uses Stock for the whole batch.
            primary,rescue,dense,sampler_retry=collective.last_row_counts
            if not fallback and primary+rescue+dense!=m:
                raise RuntimeError('query fallback row accounting mismatch')
            for key,value in (
                ('attempted_rows',m),('primary_rows',0 if fallback else primary),
                ('sparse_rescue_rows',0 if fallback else rescue),
                ('dense_fallback_rows',0 if fallback else dense),
                ('fast_rows',0 if fallback else primary+rescue),
                ('full_stock_rows',m if fallback else 0),
                ('compact_sampler_rescue_rows',0 if fallback else sampler_retry)):
                stats[key]=stats.get(key,0)+value
            # Diagnostic-only: distinguish incomplete head support from an
            # unresolved native top-p tie. Never read row diagnostics during
            # the throughput run or add a second normal-path CPU decision.
            if serving_diag and state['rank']==0:
                reasons=sampler.reason[:m]
                failures=getattr(sampler,'query_rescue_failure',None)
                incomplete=getattr(sampler,'query_incomplete',None)
                repaired=getattr(sampler,'query_token_repair',None)
                counts={'sampler_reason_unresolved':(reasons==1).sum(),
                        'sampler_reason_malformed':(reasons==4).sum()}
                if incomplete is not None:counts['sampler_reason_incomplete']=incomplete[:m].sum()
                if repaired is not None:counts['sampler_reason_token_repair']=repaired[:m].sum()
                if failures is not None:
                    for code,label in ((1,'empty'),(2,'split_tie'),(3,'nonprefix'),(4,'changed')):
                        counts['sampler_reason_rescue_'+label]=(failures[:m]==code).sum()
                for key,value in zip(counts,torch.stack(tuple(counts.values())).tolist()):
                    stats[key]=stats.get(key,0)+int(value)
        if dynamic and fallback:
            if serving_timing:
                from .profiling import begin_fallback,end_fallback
                timer=begin_fallback()
                result=old_runner(self,hidden_states,ib,grammar_output)
                end_fallback(state,m,timer)
                if serving_diag:serving_report(m)
                return result
            if serving_diag:serving_report(m)
            return old_runner(self,hidden_states,ib,grammar_output)
        if profile and mode=='speed' and fallback:
            from .profiling import begin_fallback
            fb_timer=begin_fallback()
        else:fb_timer=None
        if fallback or query_shadow:
            ref=self.model_state.compute_sample_logits(x)
            if ref is None or tuple(ref.shape)!=(m,state['n']) or ref.dtype!=state['head'].w.dtype:raise RuntimeError('actual TP2 Stock must return full logits on both ranks')
        if fallback:
            token,filtered=old_sample(s,ref.clone(),*args,return_logprobs=False)
        if fb_timer is not None:
            from .profiling import end_fallback
            end_fallback(state,m,fb_timer)
        if query_shadow and not fallback:
            # Untimed: both ranks project the very same selected hidden rows
            # with the original native head, not a second generated sequence.
            ref_token,_=old_sample(s,ref.clone(),*args,return_logprobs=False)
            actual=token.reshape(-1).long();native=ref_token.reshape(-1).long()
            absent=~(sampler.keys[:m].long()==native[:,None]).any(dim=1)
            vote=torch.stack((actual,native,absent.long()))
            peers=[torch.empty_like(vote) for _ in range(2)]
            dist.all_gather(peers,vote,group=get_tp_group().device_group)
            a,b=peers
            actual_bad=a[0]!=b[0];ref_bad=a[1]!=b[1]
            different=(a[0]!=a[1])|(b[0]!=b[1])|actual_bad|ref_bad
            counts=torch.stack((different.sum(),(a[2].bool()|b[2].bool()).sum(),ref_bad.sum(),actual_bad.sum())).tolist()
            for name,value in zip(('shadow_checked_rows','shadow_mismatch_rows','shadow_native_not_in_packet','shadow_ref_rank_bad','shadow_actual_rank_bad'),(m,*counts)):
                stats[name]=stats.get(name,0)+value
            # Full global top-k and raw packet audit, separate from the
            # sampled token comparison. The production route is unchanged.
            from .query_shadow_audit import audit_packet,merge_stats
            raw_packet=payload(gathered_sync,m,p.packet_cap)
            softcap=state.get('softcap')
            raw_ref=ref
            if softcap is not None:
                # Outside the timed path: reconstruct the raw reference for
                # interval and bit audits, while top-k uses actual capped values.
                raw_ref=tensor_model_parallel_all_gather(state['stock'](x),dim=-1)
            audit_state={key:p.state[key][:m] for key in ('mask','bad','threshold')}
            audit=audit_packet(ref,raw_packet,sampler.keys[:m],opt['k'],p.packet_cap,state['rank'],audit_state,get_tp_group().device_group,raw_ref=raw_ref,softcap=softcap)
            merge_stats(stats,audit)
        if serving_shadow and not fallback:
            token=shadow_sample(self,s,x,args,token,m)
        if serving_diag:serving_report(m)
        # No diagnostics I/O or extra counter reads on the timed path.
        return make_sampler_result(s,ib,token)
    if late_init:
        from .late_init import install_post_capture
        install_post_capture(GPUModelRunner,pending_init,initialize_after_capture,
            memory_info=torch.cuda.mem_get_info,synchronize=torch.cuda.synchronize,rank=get_tensor_model_parallel_rank,cut_stage=startup_cut)
    GPUModelRunner.load_model=load;GPUModelRunner.execute_model=execute;GPUModelRunner.sample=runner;_installed=True
    print('[LightHead TP2] TP2 hook',mode,flush=True)

