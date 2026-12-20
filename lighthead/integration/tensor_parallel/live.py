"""Experimental TP2 runner. Local Top-k or full candidate packet and certified sampler.
The single-gather strategy communicates eligibility in a fixed-size packet.
Other strategies retain explicit eligibility and fallback voting.
"""
import functools,inspect,json,os
from pathlib import Path
from collections import Counter
from lighthead.utils.common import write,sha
from .contract import geometry,choose_cap,split_unsafe,validate_evidence
from .strategies import GRAPH,SYNC,packet_geometry,select_graph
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
    state['counts'].clear();state.pop('profile_samples',None)
    for shape in state['shapes'].values():
        for key in list(shape):
            if key in ('audited','sparse','global_fast','global_fallback','sparse_global_fast','both_sparse_global_fast','compact_certified','candidate_native','union_sum','union_max','local_steps','union_measured_steps','shadow_checked_rows','shadow_mismatch_rows','shadow_native_not_in_packet','shadow_ref_rank_bad','shadow_actual_rank_bad','fast_rows','attempted_rows','primary_rows','sparse_rescue_rows','dense_fallback_rows','full_stock_rows','compact_sampler_rescue_rows') or key.startswith(('sampler_route','sampler_reason','local_wire_','local_cutoff_','local_support_','rank_local_','shadow_','timed_sampler_route')):
                shape[key]=0


def install(runtime_config=None):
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
    from vllm.v1.worker.gpu.sample import sampler as mod,states as stmod
    from vllm.v1.sample.ops import topk_topp_sampler as fmod
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
    from lighthead.sampling.policy import Policy,allowed,serving_rows
    from lighthead.sampling.sampler import check_native
    from lighthead.core.compact.graph import qualify_temperature
    from lighthead.data.checkpoint_tools.capture import digest
    from lighthead.native.qualification_tools.dispatch import bits_bad
    from lighthead.bounds.directed.audit import audit_list
    from lighthead.native.lt_backend.native import open_library,qualify,restore
    from lighthead.native.lt_backend.gate import geometry as capacity_grid,validated_caps
    from lighthead.integration.vllm.shard import build_shard_head
    from lighthead.integration.vllm.live import fingerprint
    from lighthead.integration.vllm.contract import model_class_ok,validate_config,head_model,model_state_ok,model_class_issue,projection_issues,class_name,GEMMA4_TYPES,QWEN4_TYPES
    from lighthead.integration.vllm.speculative import verification_allowed
    from lighthead.integration.vllm.greedy_target import sample_target
    from .path import LocalPath
    from .sampler import DeferredSampler
    from .packet import decode
    from .speculative import DistributedGreedyProjection,merge_winners,shard_range,target_capacities,target_supported
    from lighthead.tuning.runtime import bind,identity,startup_check
    from .plan import load_rank_plan,shared_capacity,capacity_for_m
    cfg=runtime_config if runtime_config is not None else json.loads(Path(os.environ['LIGHTHEAD_TP_CONFIG']).read_text());public=cfg.get('public_startup',False);mode=cfg['mode'];root=Path(cfg['root']);opt=cfg['sampler'];ms=cfg['batch_sizes']
    dynamic=bool(cfg.get('serving_dynamic'))
    from lighthead.integration.runtime_compat import relaxed_runtime,version_issue,configure_reference_sampler,runner_api_issue,bf16_enabled
    relaxed=relaxed_runtime(cfg)
    issue=version_issue(vllm.__version__,relaxed=relaxed)
    if issue:raise RuntimeError(issue)
    if mode not in ('stock','audit','speed') or not cfg['assume_native_rn'] or not cfg['assume_humming_rn']:raise RuntimeError('LightHead TP2 requires explicit RN assumptions')
    check_native(strict=not relaxed);native=fmod.apply_top_k_top_p_pytorch
    old_runner=GPUModelRunner.sample;old_sample=mod.Sampler.sample;old_load=GPUModelRunner.load_model;old_execute=GPUModelRunner.execute_model;old_apply=LogitsProcessor._apply_head
    issue=runner_api_issue(GPUModelRunner,mod.Sampler)
    if issue:raise RuntimeError(f'LightHead incompatible vLLM {vllm.__version__}: {issue}')
    if not dynamic:configure_reference_sampler()
    representative=cfg.get('strategy')=='representative'
    graph_gather=cfg.get('strategy') in GRAPH
    single_gather=cfg.get('strategy') in SYNC
    if cfg.get('strategy')=='single_gather_graph' and ms!=[cfg['bench']['concurrency']]:raise RuntimeError('legacy collective graph requires exactly one configured M')
    profile=bool(cfg.get('profile',False))
    query_fallback=bool(cfg.get('tp2_query_fallback',False))
    query_mode=cfg.get('tp2_query_mode','legacy')
    seed_mode=cfg.get('tp2_seed_mode','native')
    query_shadow=bool(cfg.get('tp2_query_shadow',False))
    optimized_query=query_fallback and query_mode!='legacy'
    if seed_mode!='native' and (not optimized_query or seed_mode not in ('rowwise','rowwise_splitk')):raise ValueError('rowwise seed requires optimized query path')
    global_threshold=query_mode=='direct_fused_global'
    if global_threshold and (not optimized_query or dynamic or seed_mode!='native' or not graph_gather):raise ValueError('global threshold requires fixed native-seed collective graph')
    if query_shadow and (not query_fallback or dynamic or profile):raise ValueError('query shadow requires fixed diagnostic query route')
    if query_fallback and (not public or mode=='audit' or cfg.get('strategy')!='full_gather_graph' or cfg['variant'] not in ('progressive_int5','progressive_int6','progressive_int7')):
        raise ValueError('query fallback requires public three-stage progressive INT5/6/7 full_gather_graph speed mode')
    state=dict(runner=None,paths={},m=0,verification=None,policy=Policy(opt['k'],opt['p'],opt['temperature'],dynamic=dynamic),counts=Counter(),shapes={},bad=0,rank=None,meta={})
    startup_diag=None
    if public and os.getenv('LIGHTHEAD_DEV_DIAGNOSTICS_DIR') and os.getenv('LIGHTHEAD_DEV_STARTUP_DIAGNOSTICS')=='1':
        from lighthead.integration.startup_diagnostics import RankDiagnostics
        startup_diag=RankDiagnostics(torch,root)
    def snapshot(stage,**fields):
        if startup_diag is not None:
            startup_diag.snapshot(state['rank'],stage,**fields)
    def save():
        if state['rank'] is None or (public and not os.getenv('LIGHTHEAD_DEV_DIAGNOSTICS_DIR')):return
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
        elif mode=='speed' and not single_gather and cfg.get('strategy')!='rank0_refinement':
            for sm,path in state['paths'].items():
                steps,sparse,union=path.stats.tolist();state['shapes'][str(sm)].update(local_steps=steps,sparse=sparse,union_sum=union)
        if not reset and optimized_query and mode=='speed':
            for sm,path in state['paths'].items():
                metrics=path.stats.tolist()[3:]
                state['shapes'][str(sm)].update(zip(
                    ('rank_local_fused_rows','rank_local_tiled_rows','rank_local_terminal_candidates',
                     'rank_local_terminal_valid_rows','rank_local_head_rows'),metrics))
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
    @functools.wraps(old_load)
    @torch.inference_mode()
    def load(self,*a,**kw):
        result=old_load(self,*a,**kw);state['runner']=self;rank=get_tensor_model_parallel_rank();state['rank']=rank
        tp=get_tensor_model_parallel_world_size()
        if tp<2 or get_pp_group().world_size!=1:raise RuntimeError('LightHead sharded head requires TP>=2 and PP1')
        state['meta']=dict(ready=False,rank=rank,tp=tp,mode=mode,reference='pytorch_native',variant=cfg['variant'])
        snapshot('model_loaded')
        if mode=='stock':state['meta']['ready']=True;save();return result
        spec=getattr(self,'speculative_config',None)
        has_spec=spec is not None or getattr(self,'speculator',None) is not None
        spec_target=public and dynamic and target_supported(self,spec,RejectionSampler)
        def model_contract():
            if (has_spec or tp>2) and self.model_config.hf_config.model_type in GEMMA4_TYPES+QWEN4_TYPES:
                raise RuntimeError('Gemma4/Qwen3.8/Qwen4 sharded acceleration requires ordinary TP2 sampling')
            if (has_spec or tp>2) and not spec_target:
                raise RuntimeError('sharded speculative target requires standard rejection, fixed draft allocation and unsharded sampling')
            model=self.model;hf=self.model_config.hf_config
            issue=model_class_issue(model,hf,require_vocab_alignment=not spec_target,performance=relaxed and not spec_target)
            if issue is not None:raise RuntimeError('unsupported sharded model family: '+issue)
            model=head_model(model,hf,performance=relaxed and not spec_target);lm=model.lm_head;lp=model.logits_processor;w=getattr(lm,'weight',None)
            if w is None:raise RuntimeError('missing floating LM head weight')
            if not callable(getattr(getattr(lm,'quant_method',None),'apply',None)):
                raise RuntimeError('TP2 requires a callable local LM head quant_method.apply')
            if spec_target:
                n,d=validate_config(hf.to_dict(),require_vocab_alignment=False)
                stride=int(lm.num_embeddings_per_partition)
                start,end=shard_range(n,stride,tp,rank)
            else:
                n,d,stride=geometry(hf.to_dict(),performance=relaxed)
                start,end=rank*stride,(rank+1)*stride
            progressive=cfg['variant'] in ('progressive_int5','progressive_int6','progressive_int7')
            new_model=hf.model_type in GEMMA4_TYPES+QWEN4_TYPES
            native16=public and tp==2 and not has_spec and mode=='speed' and cfg['strategy']=='full_gather_graph' and progressive
            gemma_softcap=(native16 and (relaxed or hf.model_type in GEMMA4_TYPES) and getattr(lp,'soft_cap',None) is not None
                           and (isinstance(lp,LogitsProcessor) if relaxed else type(lp) is LogitsProcessor) and query_fallback)
            issues=projection_issues(model,hf,lm,lp,shape=(stride,d),vocab=n,tp=tp,
                model_dtype=self.model_config.dtype,allowed_dtypes=(torch.float16,torch.bfloat16) if native16 else (torch.float16,),
                quant_methods=(UnquantizedEmbeddingMethod,UnquantizedLinearMethod),allow_softcap=gemma_softcap,performance=relaxed and not spec_target)
            if new_model and not native16 and not relaxed:issues.append('new model TP2 requires ordinary public three-stage progressive full_gather_graph')
            if not relaxed and hf.model_type in GEMMA4_TYPES and getattr(lp,'soft_cap',None) is not None and not gemma_softcap:
                issues.append('Gemma4 TP2 softcap requires --tp2-query-fallback and exact reviewed LogitsProcessor')
            if w.dtype==torch.bfloat16:
                from lighthead.bounds.bf16 import weight_domain_ok
                if (not native16 or not query_fallback or seed_mode!='native' or not bf16_enabled(performance=relaxed)
                    or not 2.**-20<=opt['temperature']<=2.**20 or not weight_domain_ok(w)):
                    issues.append('BF16 TP2 requires experimental BF16, native seed, query fallback, bounded temperature and supported weight domain')
            if not (type(self.model_state) is DefaultModelState if spec_target else model_state_ok(self.model_state,hf,performance=relaxed)):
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
        if public:
            problem=None
            try:local=model_contract()
            except (AttributeError,RuntimeError,ValueError,KeyError,TypeError) as e:problem=str(e);local=None
            # The model is loaded on the worker device on both ranks. Vote even
            # if a local model or layout is unsupported. Never unilateral bypass.
            device=self.device
            if agree(local is not None,device)!=tp:
                state['disabled']=True;state['meta']['startup_rejection']=problem or 'peer model unsupported'
                print(f'[LightHead] TP{tp} Stock only:',state['meta']['startup_rejection'],flush=True);save();return result
        else:local=model_contract()
        model,hf,lm,lp,w,n,d,stride,start,end=local
        s=end-start
        softcap=None
        if getattr(lp,'soft_cap',None) is not None:
            from lighthead.integration.vllm.softcap import Softcap16
            softcap=Softcap16(lp.soft_cap,w.device,w.dtype)
        if single_gather and not spec_target:
            # Identical compact arithmetic and fixed packet shape are required
            # for independently derived fallback decisions. Check once, outside
            # the timed decode path; no rank-specific native sampler is used.
            import hashlib,triton
            props=torch.cuda.get_device_properties(w.device)
            contract=dict(name=props.name,cc=[props.major,props.minor],sms=props.multi_processor_count,torch=str(torch.__version__),cuda=torch.version.cuda,triton=triton.__version__,sampler=opt,ms=ms,fp64=bool(self.sampler.use_fp64_gumbel),strategy=cfg['strategy'],query_fallback=query_fallback,query_mode=query_mode,seed_mode=seed_mode,query_shadow=query_shadow,dtype=str(w.dtype),softcap=softcap.cap if softcap is not None else None,variant=cfg['variant'])
            signature=hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).digest()
            local=torch.tensor(list(signature),device=w.device,dtype=torch.uint8)
            peers=[torch.empty_like(local) for _ in range(2)]
            dist.all_gather(peers,local,group=get_tp_group().device_group)
            if not torch.equal(peers[0],peers[1]):
                if public:
                    state['disabled']=True;state['meta']['startup_rejection']='GPU/sampler contract differs between ranks';print('[LightHead] TP2 Stock only: GPU/sampler contract differs between ranks',flush=True);save();return result
                raise RuntimeError('single_gather requires matching GPU and compact sampler contracts; use local_topk for heterogeneous GPUs')
            state['sync_contract']=contract
        before=torch.cuda.memory_allocated(w.device);reserved=torch.cuda.memory_reserved(w.device)
        if public:
            from lighthead.integration.public_runtime import asset_for,final_norm,tp2_capacities,native_startup,prime_native
            startup_shapes=(target_capacities(cfg,n-(tp-1)*stride) if spec_target
                            else {m:tp2_capacities(m,cfg) for m in ms})
            if not startup_shapes:
                state['disabled']=True;print(f'[LightHead] TP{tp} Stock only: no LM-head shape fits every shard',flush=True);return result
        shape_ms=list(startup_shapes) if public else ms
        real_w=w[:s] if s!=stride else w
        if public and not cfg.get('tp2_assets_override'):
            wh=digest(w);file,asset=asset_for(real_w,final_norm(model,hf,performance=relaxed),digest(real_w) if s!=stride else wh,cfg['asset_cache']);r=dict(weight=wh,sha256=sha(file))
        else:
            assets=Path(cfg['tp2_assets_override'] if public else cfg['assets']);man=json.loads((assets/'manifest.json').read_text());r=man['assets'][str(rank)];file=assets/r['file'];wh=digest(w)
            if not man.get('complete') or man['n']!=n or man['d']!=d or r['weight']!=wh or r['sha256']!=sha(file):raise RuntimeError('rank-specific asset mismatch')
            asset=torch.load(file,map_location='cpu',weights_only=True)
        if not asset.get('data_free') or any(asset['meta'].get(k)!=v for k,v in dict(n=s,k=d,vocab=s,sha256_fp16=wh).items()):raise RuntimeError('rank metadata mismatch')
        stock=lambda x:old_apply(lp,lm,x,None)
        z=torch.zeros((1,d),device=w.device,dtype=w.dtype);stock(z);torch.cuda.synchronize(w.device)
        projection=F.linear
        lib=open_library(root/f'lt_rank{rank}')
        # Fingerprint source and binary identities. Exclude only run-local paths/mode.
        if public:
            fixed={k:v for k,v in cfg.items() if k not in ('mode','root','cache_dir','asset_cache','batch_sizes','profile','tp2_assets_override')};fixed['asset']=str(file.resolve());fixed['tuning_plan_sha']=None
        else:
            fixed={k:v for k,v in cfg.items() if k not in ('mode','root','evidence','assets','bench')};fixed['engine_contract']={k:cfg['bench'][k] for k in ('model','linear_backend','concurrency','input_len','output_len','warmup','gpu_memory_utilization','kv_cache_memory_bytes','eager')};fixed['engine_contract']['max_model_len']=cfg['bench'].get('max_model_len');fixed['asset']=str(file.resolve());fixed['tuning_plan_sha']=sha(cfg['tuning_plan']) if cfg.get('tuning_plan') else None
        key=fingerprint(w,wh,fixed,old_sample,old_runner);key['lt_version']=int(lib.lib.hs_version());key['rank']=rank;key['fp64_gumbel']=bool(self.sampler.use_fp64_gumbel);key['dispatch_env']={k:v for k,v in os.environ.items() if k.startswith(('CUBLAS_','TORCH_CUBLAS_','PYTORCH_CUDA_','NVIDIA_TF32_','VLLM_MARLIN_'))};key['tp']=tp;key['asset_sha256']=r['sha256'];key['projection_sha']=sha(inspect.getsourcefile(old_apply));key['quant_method_sha']=sha(inspect.getsourcefile(type(lm.quant_method)));key['model_state_sha']=sha(inspect.getsourcefile(type(self.model_state).compute_sample_logits));key['tensor_parallel_sources']={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')};key['precision']={'tf32':torch.backends.cuda.matmul.allow_tf32,'fp16_reduced':torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,'fp16_accum':getattr(torch.backends.cuda.matmul,'allow_fp16_accumulation',None),'bf16_reduced':torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction}
        key['tensor_layout']=dict(shape=list(w.shape),stride=list(w.stride()),dtype=str(w.dtype))
        if softcap is not None:key['softcap']=dict(cap=softcap.cap,source=sha(inspect.getsourcefile(type(lp))),adapter=sha(inspect.getsourcefile(type(softcap))))
        if spec_target:key['vocab_shard']=[start,end,stride]
        # Canonical JSON normalizes any tuples before evidence comparison.
        if not public:key['rank_assets_manifest_sha']=sha(assets/'manifest.json')
        if graph_gather and not spec_target:key['collective_graph_contract']=dict(nccl=str(torch.cuda.nccl.version()),backend='dedicated_nccl_group',environment={k:v for k,v in os.environ.items() if k.startswith(('NCCL_','TORCH_NCCL_'))})
        key=json.loads(json.dumps(key,sort_keys=True));state['key']=key
        evidence=None
        if mode=='speed' and not public:evidence=validate_evidence(json.loads((Path(cfg['evidence'])/f'rank{rank}.json').read_text()),key,ms,cfg['min_audit_batches'])
        if cfg.get('strategy')=='rank0_refinement':
            from .centralized import build
            build(state,cfg,w,asset,man,assets,lib,stock,evidence,self.sampler.use_fp64_gumbel,get_tp_group().device_group)
            torch.cuda.synchronize(w.device)
            extra=max(torch.cuda.memory_allocated(w.device)-before,torch.cuda.memory_reserved(w.device)-reserved)
            if isinstance(getattr(self,'model_memory_usage',None),(int,float)):self.model_memory_usage+=extra
            state['meta']['additional_bytes']=extra;save();return result
        seed_rows_by_shape={}
        if spec_target:
            from .speculative import uses_split_seeds
            seed_rows_by_shape={
                m:min(m,final//cfg['seed_count'])
                for m,(_,final) in startup_shapes.items() if uses_split_seeds(cfg,m)
            }
        seed_requirements={m:rows*cfg['seed_count'] for m,rows in seed_rows_by_shape.items()}
        if public:
            snapshot('qualification_start')
            prepared=prime_native(cfg['cache_dir'],key,lib,w,startup_shapes,cfg['seed_count'],cfg['probes'],cfg['workspace_mib']*1024**2,cfg['full_algos'],seed_requirements=seed_requirements)
            snapshot('qualification_end',fresh_ms=sorted(prepared))
        # Screen real rows only. Native descriptors above still qualify against
        # vLLM's original local GEMM width, including physical padding.
        # Bound startup caching pressure before the persistent graph captures.
        metadata_guard=None;head_problem=None;h=None
        try:
            if public:
                from lighthead.core.metadata.memory import MetadataMemoryGuard
                metadata_guard=MetadataMemoryGuard(w.device)
            h,padded=build_shard_head(real_w,asset,cfg['variant'],ctas=cfg['ctas'],warps=cfg['warps'],pipeline=cfg['pipeline'],seed_backend=cfg['seed_backend'],memory_guard=metadata_guard)
            if metadata_guard is not None:
                metadata_guard.checkpoint('complete',force=True,report=True)
                state['meta']['metadata_memory']=metadata_guard.summary()
        except (ValueError,RuntimeError) as exc:
            if not public:raise
            head_problem=str(exc)
        del asset
        snapshot('metadata_ready')
        if public and agree(head_problem is None,w.device)!=tp:
            state['disabled']=True;state['meta']['startup_rejection']=head_problem or 'peer head metadata rejected'
            print(f'[LightHead] TP{tp} Stock only: {state["meta"]["startup_rejection"]}',flush=True);save();return result
        h.sample_k=1 if spec_target else opt['k'];h.softcap=softcap
        grid=None if spec_target else capacity_grid(s,h.sample_k,cfg['seed_count'],max(shape_ms),limit=2048)
        paths={};shapes={};samplers={}
        configs,planned=load_rank_plan(cfg.get('tuning_plan'),h,r['sha256'],cfg['variant'],rank,shape_ms,dict(cfg,fp64_gumbel=bool(self.sampler.use_fp64_gumbel)))
        bind(h,configs);startup_check(h,configs)
        if graph_gather and not spec_target:
            from .collective_graph import new_graph_group,CollectiveHeadGraph
            state['graph_group']=new_graph_group(rank)
            state['collective_graphs']={}
        scratch=None
        if public and cfg.get('share_workspace'):
            if not graph_gather:raise RuntimeError('shared TP2 workspace requires serial collective graph')
            from lighthead.native.lt_backend.workspace import SharedWorkspace
            scratch=SharedWorkspace(real_w,max(shape_ms),max(c for cs,_ in startup_shapes.values() for c in cs),cfg['workspace_mib']*1024**2)
            h.shared_workspace=scratch
        hits=[];profiled=[];missing=[]
        for m in shape_ms:
            snapshot('shape_start',m=m)
            x=torch.zeros((m,d),device=w.device,dtype=w.dtype)
            if not public:
                requested=planned.get(str(m),capacity_for_m(m,cfg['capacity'],cfg.get('adaptive_capacity',False),cfg.get('wire_capacity',0) if cfg['strategy'].startswith('support_gather') else 0));cap_request=shared_capacity(grid,requested)
            if public:
                requested,cap_request=startup_shapes[m]
                if spec_target:
                    # The smallest shard can add its exact width to the grid.
                    valid_capacity=max(requested)<=min(s,4096)
                else:
                    valid_capacity=all(c in grid for c in requested)
                if not valid_capacity:raise RuntimeError('public capacity outside actual shard geometry')
                required=seed_requirements.get(m)
                b,q,caps,hit,_=native_startup(cfg['cache_dir'],key,lib,w,m,requested,cfg['seed_count'],cfg['probes'],stock,cfg['workspace_mib']*1024**2,cfg['full_algos'],cap_request,prepared=prepared,scratch=scratch,seed_required=required)
                # Agree before any rank constructs a graph for this shape.
                if agree(cap_request in caps and any(c>=(m*cfg['seed_count'] if required is None else required) for c in caps),w.device)!=tp:
                    if b is not None:b.close()
                    missing.append(m);continue
                seed,cap=choose_cap(caps,seed_rows_by_shape.get(m,m),cfg['seed_count'],cap_request)
                if cap!=cap_request:
                    raise RuntimeError('public TP2 rank capacity contract mismatch')
                (hits if hit else profiled).append(m)
            elif mode=='audit':
                b,q=qualify(lib,w,m,grid,cfg['seed_count'],cfg['probes'],stock,cfg['workspace_mib']*1024**2,cfg['full_algos']);caps=validated_caps(q,m,grid,cfg['seed_count'],'all');seed,cap=choose_cap(caps,m,cfg['seed_count'],cap_request)
                if cap!=cap_request:raise RuntimeError('both ranks require exact common packet capacity; choose another --capacity or retune')
            else:
                old=evidence[str(m)];q=old['qualification'];caps=validated_caps(q,m,grid,cfg['seed_count'],'all');seed,cap=choose_cap(caps,m,cfg['seed_count'],cap_request)
                if cap!=cap_request:raise RuntimeError('both ranks require exact common packet capacity; choose another --capacity or retune')
                if old['cap']!=cap or old['seed_cap']!=seed:raise RuntimeError('rank cached capacity mismatch')
                b,_=restore(lib,w,m,sorted({seed,cap}),q,cfg['seed_count'],cfg['probes'],stock,cfg['workspace_mib']*1024**2,cfg['full_algos'])
            if startup_diag is not None:
                import hashlib
                descriptor_digest=hashlib.sha256(json.dumps(q,sort_keys=True).encode()).hexdigest()
                snapshot('native_restore_complete',m=m,cache_hit=(hit if public else None),
                         qualification_sha256=descriptor_digest,seed_cap=seed,cap=cap)
            # Explicitly qualify local stock callable against actual F.linear before capture.
            projection_ok=True
            for test in (x,torch.randn_like(x)*.125):
                if bits_bad(stock(test),projection(test,w)):projection_ok=False
            if public:
                if agree(projection_ok,w.device)!=tp:
                    b.close();missing.append(m);print(f'[LightHead] M={m} Stock only: local projection mismatch',flush=True);continue
            elif not projection_ok:raise RuntimeError('rank native projection differs from F.linear')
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
            width,support=packet_geometry(cfg['strategy'],cap,opt['k'],cfg.get('wire_capacity',32))
            h.bind_native(b)
            if query_fallback:
                from .query_fallback import QueryFallbackPath
                if optimized_query:
                    from .query_optimized import OptimizedQueryFallbackPath
                    path=OptimizedQueryFallbackPath(h,x,sorted({seed,cap}),cap,cfg['seed_count'],stock,rank=rank,dynamic=dynamic,profile=profile,query_mode=query_mode,seed_mode=seed_mode)
                else:
                    path=QueryFallbackPath(h,x,sorted({seed,cap}),cap,cfg['seed_count'],stock,rank=rank,dynamic=dynamic,profile=profile)
            else:
                path=LocalPath(h,x,sorted({seed,cap}),cap,cfg['seed_count'],stock,cfg['policy'],rank=rank,packet_topk=opt['k'] if cfg['strategy'] in ('single_gather','single_gather_graph','representative','local_topk') else None,packet_support=width if support else None,graph=not graph_gather,dynamic=dynamic)
            sampler=DeferredSampler(m,n,path.packet_cap,w.device,opt['k'],opt['p'],opt['temperature'],self.sampler.use_fp64_gumbel,sync_rows=(m if graph_gather else max(ms)) if single_gather else None,graph=not graph_gather,sync_allow_pad=single_gather and (support or cfg['strategy'].startswith('full_gather')),dynamic=dynamic,query_fallback=query_fallback,optimized_query=optimized_query,dtype=w.dtype,softcap=softcap) if not representative or rank==0 else None
            samplers[m]=sampler
            if graph_gather:
                collective=CollectiveHeadGraph(path,sampler,state['graph_group'],profile=profile)
                collective.startup_check(test,rank)
                state['collective_graphs'][m]=collective
                state['meta']['collective_graph_captured']=True
            else:
                path.force.fill_(True)
                try:
                    packet=path.run(test)
                    if int(path.route.item())!=0 or bool((packet[:,0]!=0).any()):raise RuntimeError('forced local fallback flag failed')
                    if sampler is None:pass
                    elif single_gather:
                        from .sync_wire import reference_attach
                        wire=reference_attach(packet,sampler.seeds,sampler.pos,max(ms))
                        sampler.run(torch.cat((wire,wire),dim=1))
                    else:sampler.run(torch.cat((packet,packet),dim=1),sampler.seeds,sampler.pos)
                    if sampler is not None and int(sampler.route.item())!=3:raise RuntimeError('forced deferred global fallback failed')
                finally:path.force.zero_()
            snapshot('shape_ready',m=m,collective_graph=bool(graph_gather and not spec_target))
            path.stats.zero_();paths[m]=path;shapes[str(m)]=dict(cap=cap,packet_cap=path.packet_cap,seed_cap=seed,qualification=q,audited=0,sparse=0,global_fast=0,global_fallback=0,sparse_global_fast=0,both_sparse_global_fast=0,union_sum=0,union_max=0)
        if public and not paths:
            state['disabled']=True;state['meta']['startup_rejection']='no common Native-qualified shape';print(f'[LightHead] TP{tp} Stock only: no common Native-qualified shape',flush=True);save();return result
        if spec_target:
            verification=DistributedGreedyProjection(paths,scratch,state['counts'],tensor_model_parallel_all_gather,n,stride,tp,self.speculator)
            state.update(verification=verification,paths=paths)
            torch.cuda.synchronize(w.device)
            extra=max(torch.cuda.memory_allocated(w.device)-before,torch.cuda.memory_reserved(w.device)-reserved)
            if isinstance(getattr(self,'model_memory_usage',None),(int,float)):self.model_memory_usage+=extra
            state['meta'].update(ready=True,additional_bytes=extra,speculative_target_shapes=sorted(paths))
            print(f'[LightHead] TP{tp} speculative target rank={rank} ready M={sorted(paths)}',flush=True)
            return result
        # Exhaustive binary16 order check on the full global sampler width.
        temp_cases=qualify_temperature(opt['temperature'],n,w.device,dtype=w.dtype)
        if single_gather and not graph_gather:
            # Even if one rank cannot use the fast path, both send this fixed
            # wire shape. An all-zero packet explicitly requests Stock bypass.
            widths={p.packet_cap for p in paths.values()}
            if len(widths)!=1:raise RuntimeError('dynamic eager gather requires identical wire widths')
            state['wire_width']=widths.pop()
            state['sync_wire']=torch.empty((max(ms),state['wire_width']+4),device=w.device,dtype=torch.int64)
            state['sync_bypass']=torch.zeros_like(state['sync_wire'])
            state['sync_decision']=torch.empty(4,device=w.device,dtype=torch.int32)
        if representative:
            from .representative import Representative
            state['representative']=Representative(rank,max(ms),opt['k'],w.device,get_tp_group().device_group)
        torch.cuda.synchronize(w.device);extra=max(torch.cuda.memory_allocated(w.device)-before,torch.cuda.memory_reserved(w.device)-reserved)
        if isinstance(getattr(self,'model_memory_usage',None),(int,float)):self.model_memory_usage+=extra
        state.update(paths=paths,samplers=samplers,shapes=shapes,stock=stock,head=h,lib=lib,n=n,s=s,softcap=softcap)
        state['meta'].update(ready=True,local_n=s,padded_n=padded,additional_bytes=extra,additional_allocated_bytes=torch.cuda.memory_allocated(w.device)-before,additional_reserved_bytes=torch.cuda.memory_reserved(w.device)-reserved,shared_workspace=scratch is not None,shared_workspace_bytes=scratch.bytes if scratch is not None else 0,temperature_cases=temp_cases,profiler_qualification=mode=='audit' and not public,isolated_qualification=public,caps={str(m):p.cap for m,p in paths.items()},tuned_configs=configs,strategy=cfg.get('strategy'),packet_caps={str(m):p.packet_cap for m,p in paths.items()},packet_bytes={str(m):(16*(m if graph_gather else max(ms))*(p.packet_cap+4) if single_gather else 16*m*(p.packet_cap+1)) for m,p in paths.items()},sync_contract=state.get('sync_contract'),normal_collectives=2 if representative or global_threshold else 1 if single_gather else 3,normal_host_decisions=1 if single_gather or representative else 2);
        state['meta'].update(dtype=str(w.dtype),softcap=softcap.cap if softcap is not None else None)
        state['meta']['tp2_query_fallback']=query_fallback
        if query_fallback:
            state['meta'].update(query_fallback_contract='relaxed_native16_and_cutoff_ties',tp2_query_mode=query_mode,tp2_seed_mode=seed_mode,tp2_query_shadow=query_shadow)
            state['meta']['global_threshold']=global_threshold
            if optimized_query:state['meta'].update(query_tile=next(iter(paths.values())).tile,query_short_tile=next(iter(paths.values())).short_tile)
        if graph_gather:state['meta']['collective_graph_shapes']=sorted(state['collective_graphs'])
        if representative:
            state['meta'].update(representative_rank=0,sampler_graphs=sorted(m for m,sm in samplers.items() if sm is not None),local_graphs=sorted(paths),packet_bytes={str(m):16*(1+max(ms)*(opt['k']+1)) for m in ms},remote_gather_bytes=8*(1+max(ms)*(opt['k']+1)),broadcast_bytes=8*(max(ms)+2))
        if public:
            state['meta'].update(cache_hit_ms=hits,profiled_ms=profiled,missing_cache_ms=missing,tp2_capacity_policy=cfg.get('tp2_capacity_policy','reference'),tp2_capacity_override=cfg.get('tp2_capacity_override',0),asset_source='legacy_rank_assets' if cfg.get('tp2_assets_override') else 'runtime_weights')
            print(f'[LightHead] TP2 rank={rank} ready M={sorted(paths)}; Native hits={hits}; fresh={profiled}; no E2E audit',flush=True)
        snapshot('head_ready',qualified_ms=sorted(paths),cache_hit_ms=hits,fresh_ms=profiled)
        save();return result
    @functools.wraps(old_execute)
    def execute(self,*a,**kw):
        if startup_diag is not None and self is state['runner']:
            startup_diag.model_execute_calls+=1
        state['m']=state['policy'].update(a[0] if a else kw['scheduler_output']) if (not dynamic or profile) and self is state['runner'] and (mode!='stock' or profile) else 0
        try:return old_execute(self,*a,**kw)
        except BaseException:state['m']=0;raise
    @functools.wraps(old_runner)
    @torch.inference_mode()
    def runner(self,hidden_states,input_batch,grammar_output):
        m=state['m'];state['m']=0;ib=input_batch
        if self is not state['runner'] or state.get('disabled') or torch.cuda.is_current_stream_capturing():return old_runner(self,hidden_states,ib,grammar_output)
        if mode=='stock':
            if profile and m in ms:
                from .profiling import profile_stock
                result=profile_stock(state,m,lambda:old_runner(self,hidden_states,ib,grammar_output))
                return result
            return old_runner(self,hidden_states,ib,grammar_output)
        if dynamic:
            m = serving_rows(ib)
        verification=state['verification']
        if verification is not None:
            if verification_allowed(self,self.sampler,ib,grammar_output,m,verification.paths,
                                    target_vocab=verification.vocab):
                tokens = verification.project(hidden_states[ib.logits_indices])
                if tokens is not None:
                    result = sample_target(tokens,ib,self.sampler,self.rejection_sampler.num_speculative_steps)
                    return result,result.num_sampled,result.num_rejected
            return old_runner(self,hidden_states,ib,grammar_output)
        if cfg.get('strategy')=='rank0_refinement':
            from .centralized import run
            return run(state,cfg,self,hidden_states,ib,grammar_output,m,old_runner,old_sample,allowed,mod.Sampler,get_tp_group().device_group,tensor_model_parallel_all_gather,save,agree)
        p=state['paths'].get(m);h=hidden_states;s=self.sampler
        # Sampling rows before vLLM's batch sharder are replicated across TP ranks.
        # Path availability was negotiated at startup.
        if dynamic and p is None:
            state['counts'][f'bypass_m{m}']+=1
            return old_runner(self,h,ib,grammar_output)
        inds=ib.logits_indices;mapping=ib.expanded_idx_mapping;seeds=s.sampling_states.seeds.gpu;positions=ib.positions
        eligible=(p is not None and (not public or bool(s.use_fp64_gumbel)==state['samplers'][m].fp64) and allowed(s,ib,grammar_output,self,opt,mod.Sampler,m,(p.seed_count if query_fallback else p.cap) if dynamic else None) and h.ndim==2 and h.shape[-1]==p.d and h.dtype==p.x.dtype and h.device==p.x.device and inds.numel()==m and mapping.numel()==m and h.is_contiguous() and all(z.ndim==1 and z.is_contiguous() and z.device==h.device and z.dtype in (torch.int32,torch.int64) for z in (inds,mapping,seeds,positions)))
        if representative:
            transport=state['representative'];sampler=state['samplers'].get(m)
            if eligible:
                x=h[inds].contiguous();packet=p.run(x)
                # Only rank zero stages RNG inputs and runs the global sampler.
                pos=positions[inds] if state['rank']==0 else None
                rng=seeds[mapping.long()] if state['rank']==0 else None
            else:packet=pos=rng=None
            active,route,token=transport.exchange(packet,m if eligible else 0,sampler,rng,pos)
            state['counts']['wire_collectives']+=2;state['counts']['host_decisions']+=1
            if not active:
                state['counts']['bypass']+=1;state['counts'][f'bypass_m{m}']+=1;return old_runner(self,h,ib,grammar_output)
            fallback=route not in (0,1);route_disagreement=False
            sparse_ranks=2 if not fallback else 0;cert_votes=2 if route==0 else 0;native_votes=2 if route==1 else 0
            pos=positions[inds] if fallback or mode=='audit' or query_shadow else None
            if mode=='audit':gathered=transport.audit_packet(m)
            if state['rank']==0:state['counts']['representative_samples']+=1
        elif single_gather:
            from .sync_kernels import attach_metadata,decision as readback_packet
            from .sync_wire import payload
            if graph_gather:
                # The unsharded InputBatch is replicated by vLLM TP. Select the graph
                # independently of allowed()/local tensor checks. Audit votes
                # before replay; speed uses the same validated scheduler contract.
                selected=select_graph(m,state['collective_graphs'])
                if len(state['collective_graphs'])>1 and mode=='audit':
                    dispatch=torch.tensor([m,selected],device=h.device,dtype=torch.int64)
                    peers=[torch.empty_like(dispatch) for _ in range(2)]
                    dist.all_gather(peers,dispatch,group=get_tp_group().device_group)
                    if not torch.equal(peers[0],peers[1]):raise RuntimeError('replicated sampling row count / graph selection mismatch')
                collective=state['collective_graphs'][selected]
                ready,route,local_sparse,union=collective.replay(eligible,h,inds,seeds,mapping,positions,states=s.sampling_states if dynamic else None)
                if profile and mode=='speed' and ready:
                    from .profiling import add_sample
                    profile_route=route
                    if query_fallback and route==0:
                        _,rescued,dense,_=collective.last_row_counts
                        profile_route='query_dense' if dense else 'query_sparse_rescue' if rescued else 0
                    add_sample(state,m,collective.last_profile,profile_route)
                state['counts']['head_graph_replays']+=1
                state['counts']['wire_collectives']+=1
                if global_threshold:state['counts']['threshold_collectives']+=1
                if ready:
                    if not eligible:raise RuntimeError('disabled rank cannot receive ready graph header')
                    p=collective.path;sampler=collective.sampler;x=p.x
                    gathered_sync=collective.packet_for_audit() if mode=='audit' or query_shadow else None;token=sampler.token.clone()
            else:
                # No eligibility collective: every runner invocation uses exactly
                # the same shape, including prefill, unsupported requests and M.
                if eligible:
                    x=h[inds].contiguous();packet=p.run(x)
                    wire=attach_metadata(packet,seeds,mapping,positions,inds,state['sync_wire'])
                else:wire=state['sync_bypass']
                gathered_sync=tensor_model_parallel_all_gather(wire,dim=-1)
                state['counts']['wire_collectives']+=1
                if tuple(gathered_sync.shape)!=(max(ms),2*(state['wire_width']+4)) or gathered_sync.dtype!=torch.int64:raise RuntimeError('single-gather wire geometry mismatch')
                if not eligible:
                    # Our own header is zero; the peer MUST also bypass regardless
                    # of its local eligibility. No host read or second vote needed.
                    state['counts']['bypass']+=1;state['counts'][f'bypass_m{m}']+=1;return old_runner(self,hidden_states,ib,grammar_output)
                sampler=state['samplers'][m]
                token=sampler.run(gathered_sync).clone()
                # One blocking GPU->CPU read, required to choose the distributed
                # Stock fallback outside a CUDA conditional node. Include counters
                # here so speed diagnostics do not force another host sync.
                ready,route,local_sparse,union=readback_packet(sampler.sync_ready,sampler.route,p.route,p.packed_count,state['sync_decision']).tolist()
            state['counts']['host_decisions']+=1
            if not ready:
                state['counts']['bypass']+=1;state['counts'][f'bypass_m{m}']+=1;return old_runner(self,hidden_states,ib,grammar_output)
            route_disagreement=False;fallback=route!=0
            # During validation ONLY, independently compare both ranks' route
            # and sampled IDs before branching. Speed relies on the matching
            # GPU contract and deterministic certificate on identical bytes.
            if mode=='audit':
                vote=torch.cat((sampler.route.reshape(1).long(),torch.where(sampler.route==0,token.reshape(-1).long(),-1)))
                peers=[torch.empty_like(vote) for _ in range(2)]
                dist.all_gather(peers,vote,group=get_tp_group().device_group)
                route_disagreement=not torch.equal(peers[0],peers[1]);fallback=fallback or route_disagreement
                gathered=payload(gathered_sync,m,p.packet_cap)
            sparse_ranks=2 if not fallback else 0;cert_votes=2 if not fallback else 0;native_votes=0
            pos=positions[inds] if fallback or mode=='audit' or query_shadow else None
            if mode=='speed':
                stats=state['shapes'][str(m)];stats['local_steps']=stats.get('local_steps',0)+1;stats['sparse']+=int(local_sparse==1)
                if union>=0:
                    stats['union_sum']+=union;stats['union_measured_steps']=stats.get('union_measured_steps',0)+1
        else:
            elig=torch.tensor([int(eligible),m if eligible else 0,(p.packet_cap if eligible else 0)],device=h.device,dtype=torch.int32)
            dist.all_reduce(elig,group=get_tp_group().device_group);votes_eligible,msum,csum=elig.tolist()
            if votes_eligible!=2:
                state['counts']['bypass']+=1;state['counts'][f'bypass_m{m}']+=1;return old_runner(self,hidden_states,ib,grammar_output)
            if msum!=2*m or csum!=2*p.packet_cap:raise RuntimeError('TP2 ranks disagree on packet geometry')
            x=h[inds].contiguous();packet=p.run(x);gathered=tensor_model_parallel_all_gather(packet,dim=-1)
            if tuple(gathered.shape)!=(m,2*(p.packet_cap+1)) or gathered.dtype!=torch.int64:raise RuntimeError('TP2 compact gather contract')
            sampler=state['samplers'][m];pos=positions[inds];rng=seeds[mapping.long()]
            token=sampler.run(gathered,rng,pos).clone()
            # Every rank enters exactly the same collectives, never inside a local IF.
            decision=torch.stack(((sampler.route>=2).to(torch.int32),p.route.to(torch.int32),(sampler.route==0).to(torch.int32),(sampler.route==1).to(torch.int32)))
            dist.all_reduce(decision,group=get_tp_group().device_group);votes,sparse_ranks,cert_votes,native_votes=decision.tolist();route_disagreement=(votes not in (0,2) or (votes==0 and (sparse_ranks!=2 or cert_votes+native_votes!=2 or cert_votes not in (0,2))));fallback=votes!=0 or route_disagreement
        stats=state['shapes'][str(m)];state['counts']['attempted']+=1
        args=(ib.expanded_idx_mapping,ib.idx_mapping,ib.idx_mapping_np,pos,ib.input_ids[inds],ib.expanded_local_pos,ib.seq_lens_cpu_upper_bound.numpy()) if fallback or mode=='audit' or query_shadow else None
        ref=None;filtered=None
        if single_gather or representative:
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
        if dynamic and fallback:
            return old_runner(self,hidden_states,ib,grammar_output)
        if profile and mode=='speed' and graph_gather and fallback:
            from .profiling import begin_fallback
            fb_timer=begin_fallback()
        else:fb_timer=None
        if fallback or mode=='audit' or query_shadow:
            ref=self.model_state.compute_sample_logits(x)
            if ref is None or tuple(ref.shape)!=(m,state['n']) or ref.dtype!=state['head'].w.dtype:raise RuntimeError('actual TP2 Stock must return full logits on both ranks')
        if fallback:
            if representative:
                # Collective full projection above, but only root runs Stock
                # sampling for supported requests; all ranks receive its token.
                if state['rank']==0:token,filtered=old_sample(s,ref.clone(),*args,return_logprobs=False)
                token=transport.fallback_token(token,m)
                state['counts']['fallback_token_broadcasts']+=1
            else:token,filtered=old_sample(s,ref.clone(),*args,return_logprobs=False)
        if fb_timer is not None:
            from .profiling import end_fallback
            end_fallback(state,m,fb_timer)
        if query_shadow and not fallback:
            # Untimed: both ranks project the very same selected hidden rows
            # with the original native head, not a second generated sequence.
            ref_token,_=old_sample(s,ref.clone(),*args,return_logprobs=False)
            actual=token.reshape(-1).long();native=ref_token.reshape(-1).long()
            absent=~(sampler.keys.long()==native[:,None]).any(dim=1)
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
            audit=audit_packet(ref,raw_packet,sampler.keys,opt['k'],p.packet_cap,state['rank'],p.state,get_tp_group().device_group,raw_ref=raw_ref,softcap=softcap)
            merge_stats(stats,audit)
        if mode=='audit':
            st=p.state;rank=state['rank'];local_ref=state['stock'](x);actual_shard=ref[:,rank*state['s']:(rank+1)*state['s']].contiguous();sparse=int(p.route.item())==1
            kth=local_ref.topk(opt['k'],dim=1).values[:,-1:];seed=local_ref.gather(1,st['seed']);rf=local_ref.float();glob_k=ref.topk(opt['k'],dim=1).values[:,-1:];keep=ref>=glob_k
            keys,values,head_good=decode(gathered,state['n'],p.packet_cap);valid=(keys>=0)&(keys<state['n']);idx=keys.long().clamp(0,state['n']-1)
            merged=torch.full_like(ref,-torch.inf)
            # Use only valid pairs; padding never writes a real vocabulary ID.
            rows=torch.arange(m,device=h.device)[:,None].expand_as(keys)
            merged[rows[valid],idx[valid]]=values[valid]
            # Audit the full certified/rescored set, not the truncated wire.
            # A cutoff tie can reject the wire although the local head succeeded.
            pc=p.packet_cap;wire_keys=keys[:,rank*pc:(rank+1)*pc];wire_vals=values[:,rank*pc:(rank+1)*pc]
            wire_valid=(wire_keys>=rank*state['s'])&(wire_keys<(rank+1)*state['s']);wire_ids=(wire_keys.long()-rank*state['s']).clamp(0,state['s']-1)
            local_keys=p.keys;local_vals=p.values.half();lv=(local_keys>=0)&(local_keys<state['s'])&sparse;li=local_keys.long().clamp(0,state['s']-1)
            local_rows=torch.arange(m,device=h.device)[:,None].expand_as(local_keys)
            local_mask=torch.zeros_like(st['mask']);local_mask[local_rows[lv],li[lv]]=True
            wire_mask=torch.zeros_like(st['mask']);wire_mask[rows[:,:pc][wire_valid],wire_ids[wire_valid]]=True
            wire_ok=gathered[:,rank*(pc+1)]==1
            wire_missing=int(((local_ref>=kth)&~wire_mask&wire_ok[:,None]).sum().item())
            wire_bad_count=int((wire_ok&(wire_valid.sum(1)!=opt['k'])).sum().item()) if p.packet_topk is not None else int((wire_ok&(wire_valid.sum(1)<opt['k'])).sum().item())
            wire_status_error=int((~wire_ok[:,None]&wire_valid).sum().item())+int((wire_ok&~torch.tensor(sparse,device=h.device)).sum().item())
            if not fallback and (not representative or rank==0):filtered=sampler.materialize(sampler.keys)
            ref_token,ref_filtered=old_sample(s,ref.clone(),*args,return_logprobs=False)
            # Rank one audits its local candidate certificate and root token
            # against native. The filtered tensor exists only on rank zero.
            filter_bad=int((filtered.contiguous().view(torch.int32)!=ref_filtered.contiguous().view(torch.int32)).sum().item()) if filtered is not None else 0
            bad=dict(stock=bits_bad(local_ref,actual_shard),bounds=int(((rf<st['lower'])|(rf>st['upper'])|~torch.isfinite(st['lower'])|~torch.isfinite(st['upper'])).sum().item()),missing=int(((local_ref>=kth)&~local_mask).sum().item()) if sparse else 0,head=bits_bad(local_vals[lv].contiguous(),local_ref.gather(1,li)[lv].contiguous()),mask=int((local_mask!=st['mask']).sum().item()) if sparse else int(lv.sum().item()),duplicates=int(lv.sum().item()-local_mask.sum().item()),seed=bits_bad(st['seed_values'].half().contiguous(),seed.contiguous()),seed_bounds=int(((seed.float()<st['seed_lower'])|(seed.float()>st['seed_upper'])|~torch.isfinite(st['seed_lower'])|~torch.isfinite(st['seed_upper'])).sum().item()),threshold=int(((st['threshold']>kth.flatten().float())|~torch.isfinite(st['threshold'])).sum().item()),list=audit_list(st),route=int(int(p.route.item()) not in (0,1) or (sparse and int(p.bad.item())!=0)),global_missing=int((keep&~torch.isfinite(merged)).sum().item()) if bool(head_good.item()) else 0,global_retained=bits_bad(values[valid].contiguous(),ref.gather(1,idx)[valid].contiguous()),filter=filter_bad,token=int((token.reshape(-1)!=ref_token.reshape(-1)).sum().item()),vote=int(route_disagreement))
            bad.update(wire_local_missing=wire_missing,wire_count=wire_bad_count,wire_status=wire_status_error,wire_duplicates=int(wire_valid.sum().item()-wire_mask.sum().item()))
            if p.packet_topk is None and p.packet_support is None:bad['wire_mask']=int((local_mask!=wire_mask).sum().item())
            error=sum(bad.values());state['bad']+=error;stats['audited']+=1;stats['sparse']+=int(sparse);stats['sparse_global_fast']+=int(sparse and not fallback);union=int(p.packed_count.item());stats['union_sum']+=union;stats['union_max']=max(stats['union_max'],union)
            route_key='sampler_route'+str(route if representative else int(sampler.route.item()))
            stats[route_key]=stats.get(route_key,0)+1
            stats['local_wire_rejected_rows']=stats.get('local_wire_rejected_rows',0)+int((~wire_ok).sum().item())
            stats['local_wire_rejected_after_rescore_rows']=stats.get('local_wire_rejected_after_rescore_rows',0)+int((~wire_ok).sum().item())*int(sparse)
            # Diagnose the 7.6% fallback: true FP16 support cardinality is
            # measured from Stock only in audit, not estimated from packet size.
            support_count=(local_ref>=kth).sum(1)
            stats['local_cutoff_tie_rows']=stats.get('local_cutoff_tie_rows',0)+int((support_count>opt['k']).sum().item())
            stats['local_support_over_wire_rows']=stats.get('local_support_over_wire_rows',0)+int((support_count>pc).sum().item())
            stats['local_support_max']=max(stats.get('local_support_max',0),int(support_count.max().item()))
            if not representative:
                for reason in range(5):
                    name='sampler_reason'+str(reason)+'_rows';stats[name]=stats.get(name,0)+int((sampler.reason==reason).sum().item())
            for k,v in bad.items():state['counts']['bad_'+k]+=v
            failed=agree(error!=0,h.device)
            if failed:
                torch.save(dict(hidden=x.cpu(),packet=gathered.cpu(),local_ref=local_ref.cpu(),merged=merged.cpu(),ref=ref.cpu(),filtered=filtered.cpu() if filtered is not None else None,ref_filtered=ref_filtered.cpu(),bad=bad),root/f'mismatch_rank{rank}.pt');save();raise RuntimeError(f'LightHead TP2 validation failed rank={rank}: {bad}')
        # No diagnostics I/O or extra counter reads on the timed path.
        num_sampled,num_rejected=get_num_sampled_and_rejected(ib.seq_lens.new_ones(ib.num_reqs),ib.seq_lens,ib.cu_num_logits,ib.idx_mapping,s.req_states.prefill_len.gpu)
        result=SamplerOutput(sampled_token_ids=token.view(-1,1),logprobs_tensors=None,num_nans=None,num_sampled=num_sampled,num_rejected=num_rejected,sampling_mask_tensors=None)
        return result,num_sampled,num_rejected
    GPUModelRunner.load_model=load;GPUModelRunner.execute_model=execute;GPUModelRunner.sample=runner;_installed=True
    print('[LightHead TP2] TP2 hook',mode,flush=True)

