"""Opt-in vLLM 0.34 V2 integration. Research uses live audit evidence; public startup uses independent Native qualification.
Experimental neutral FP16 TP1 model-family extension; all original live guards remain.
"""
import functools,inspect,json,os
from pathlib import Path
from lighthead.sampling.policy import Policy,allowed,f32,serving_rows,MIXED_SCHEDULE
from lighthead.integration.shape_policy import dispatch_shapes
from lighthead.native.lt_backend.gate import validated_caps
from lighthead.native.lt_backend.cache import identity_config,read_entry,revoke
from lighthead.utils.common import sha
_installed=False
_flush_worker=None

def flush_worker(reset=False):
    if _flush_worker is None:raise RuntimeError("TP1 worker hook not installed")
    return _flush_worker(reset)

def fingerprint(w,weight_hash,config,old_sample,old_runner):
    import torch,vllm,triton,humming
    from lighthead.integration.graph_runtime.dispatch_cache import loaded_cuda_libs
    from vllm.v1.sample.ops import topk_topp_sampler
    from vllm.v1.worker.gpu.sample import gumbel
    root=Path(__file__).resolve().parents[2]
    files={str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*')) if p.is_file() and p.suffix in ('.py','.cpp','.cu','.cuh','.h','.ptx') and 'research' not in p.relative_to(root).parts}
    # Include imported Humming implementation and the installed runner/sampler files.
    hp=Path(humming.__file__).resolve().parent
    files.update({'humming/'+str(p.relative_to(hp)):sha(p) for p in sorted(hp.rglob('*')) if p.is_file() and p.suffix in ('.py','.so','.cubin','.ptx')})
    for x in (old_sample,old_runner,inspect.unwrap(old_sample),inspect.unwrap(old_runner),topk_topp_sampler,gumbel):
        src=inspect.getsourcefile(x);files['installed/'+str(Path(src).resolve())]=sha(src)
    props=torch.cuda.get_device_properties(w.device)
    return dict(weight=weight_hash,asset=sha(config['asset']),settings={k:v for k,v in config.items() if k not in ('mode','audit_file','root')},gpu=dict(name=props.name,uuid=str(getattr(props,'uuid','unknown')),sm=list(torch.cuda.get_device_capability(w.device))),torch=str(torch.__version__),torch_git=str(torch.version.git_version),cuda=str(torch.version.cuda),vllm=str(vllm.__version__),triton=str(triton.__version__),humming=str(getattr(humming,'__version__','unknown')),libs=loaded_cuda_libs(),sources=files)

def stats_views(p,m):
    if hasattr(p,'stats_views'):return p.stats_views(m)
    # Historical non-public dispatch paths have exact-M counters only.
    return p.route_counts,p.capacity_counts,p.capacity_fast_counts,p.candidate_sum,p.candidate_max


def route_metric(i):
    # DynamicCapacityPath reserves slot 6 for a row count (not a step count).
    return 'query_dense_rows' if i==6 else f'route{i}'


class Snapshots:
    def __init__(self,paths):
        import torch
        self.items={m:[torch.empty(stats_views(p,m)[0].numel()+2*(len(p.native)+1)+2,dtype=torch.int64,pin_memory=True),torch.cuda.Event(),False] for m,p in paths.items()};self.paths=paths
    def poll(self,counts):
        for m,(buf,event,pending) in self.items.items():
            if pending and event.query():
                vs=buf.tolist();p=self.paths[m];l=len(p.native)+1;r=stats_views(p,m)[0].numel()
                for i,v in enumerate(vs[:r]):counts[f'lighthead_runtime_m{m}_{route_metric(i)}']=v
                for i,c in enumerate([0]+p.native):
                    counts[f'lighthead_runtime_m{m}_cap{c}_selected']=vs[r+i]
                    counts[f'lighthead_runtime_m{m}_cap{c}_fast']=vs[r+l+i]
                counts[f'lighthead_runtime_m{m}_candidate_sum']=vs[-2];counts[f'lighthead_runtime_m{m}_candidate_max']=vs[-1]
                self.items[m][2]=False
            if not self.items[m][2]:
                p=self.paths[m];l=len(p.native)+1
                routes,selected,fast,candidate_sum,candidate_max=stats_views(p,m)
                r=routes.numel();buf[:r].copy_(routes,non_blocking=True);buf[r:r+l].copy_(selected,non_blocking=True);buf[r+l:r+2*l].copy_(fast,non_blocking=True);buf[-2:-1].copy_(candidate_sum,non_blocking=True);buf[-1:].copy_(candidate_max,non_blocking=True);event.record();self.items[m][2]=True

def install(runtime_config=None):
    global _installed,_flush_worker
    if _installed:return
    import torch,vllm,triton as tr
    import torch.nn.functional as F
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.sample import sampler as mod,states as stmod
    from vllm.v1.sample.ops import topk_topp_sampler as fmod
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState
    from .contract import model_class_ok,head_model,validate_config,model_state_ok,model_class_issue,projection_issues,class_name,GEMMA4_TYPES,QWEN4_TYPES
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.distributed import get_tensor_model_parallel_world_size,get_pp_group
    from lighthead.integration.bootstrap import plugin
    from .speculative import GreedyProjection, draft_enabled, row_fallback_enabled, valid_draft_targets, verification_allowed
    from .greedy_target import sample_target
    from lighthead.data.checkpoint_tools.capture import digest
    from lighthead.native.lt_backend.native import open_library,qualify,restore
    from lighthead.native.lt_backend.head import NativeRescoreHead
    from lighthead.dispatch.policy import make_path,load_dispatch,live_settings,check_choice,node_count
    from lighthead.sampling.sampler import check_native
    from lighthead.sampling.kernels import stage_inputs
    from lighthead.bounds.directed.audit import audit_list
    cfg=runtime_config if runtime_config is not None else json.loads(Path(os.environ['LIGHTHEAD_RUNTIME_CONFIG']).read_text());public=cfg.get('public_startup',False);mode=cfg['mode'];opt=cfg['sampler'];counts=plugin.COUNTS
    dynamic=bool(cfg.get('serving_dynamic'))
    full_audit=bool(cfg.get('dev_full_audit'))
    profile=bool(cfg.get('profile'))
    candidate_oracle=os.getenv('LIGHTHEAD_DEV_TP1_CANDIDATE_ORACLE')=='1'
    if candidate_oracle and not profile:
        raise ValueError('candidate oracle requires TP1 diagnostic profiling')
    if profile and (not public or dynamic or full_audit or mode not in ('stock','speed')):
        raise ValueError('TP1 profiling requires ordinary fixed-request diagnostic stock/speed mode')
    execution_mode=cfg.get('execution_mode','strict')
    graph_memory=cfg.get('graph_memory','legacy')
    compact_memory=bool(public and mode=='speed' and graph_memory=='compact')
    pad_m=bool(public and mode=='speed' and cfg.get('pad_m') and execution_mode=='performance' and not full_audit)
    mixed_prefill=bool(public and mode=='speed' and execution_mode=='performance' and cfg.get('mixed_prefill',True) and not full_audit and not dynamic)
    skip_padding_rows=bool(pad_m and cfg.get('skip_padding_rows',True))
    query_rescue=bool(compact_memory and execution_mode=='performance' and cfg.get('tp1_query_rescue',True) and not full_audit)
    prune_bounds=bool(public and mode=='speed' and execution_mode=='performance' and cfg.get('tp1_prune_bounds',True) and not full_audit and not dynamic)
    if full_audit and (not public or dynamic or mode!='speed'):
        raise RuntimeError('full head audit is TP1 diagnostic speed path only')
    if not str(vllm.__version__).startswith('0.34.0') or os.getenv('LIGHTHEAD_BASE_MODE')!='stock' or mode not in ('stock','audit','speed'):raise RuntimeError('LightHead runtime requires vLLM 0.34.0 V2 stock base')
    if not cfg.get('assume_native_rn') or not cfg.get('assume_humming_rn'):raise RuntimeError('read PROOF.md: explicit RN assumptions required')
    if cfg.get('dynamic_capacity') is not True or cfg.get('lt_native') is not True:raise RuntimeError('native rescore config required')
    from lighthead.tuning.runtime import load_plan,startup_check,bind,plan_digest
    if cfg.get('multimodel_support') is not True or cfg.get('humming_native_path') is not True or cfg.get('conditional_dispatch') is not True:raise RuntimeError('conditional dispatch config required')
    check_native();native=fmod.apply_top_k_top_p_pytorch
    def pytorch_filter(logits,k,p,has_topp_only_rows=True):return native(logits,k,p,allow_cpu_sync=False)
    if not dynamic:
        mod.apply_top_k_top_p=pytorch_filter;stmod.apply_top_k_top_p=pytorch_filter;fmod.apply_top_k_top_p=pytorch_filter
    old_runner=GPUModelRunner.sample;old_sample=mod.Sampler.sample;old_load=GPUModelRunner.load_model;old_execute=GPUModelRunner.execute_model
    if tuple(inspect.signature(old_runner).parameters)!=('self','hidden_states','input_batch','grammar_output') or tuple(inspect.signature(old_sample).parameters)!=('self','logits','expanded_idx_mapping','idx_mapping','idx_mapping_np','pos','input_ids','expanded_local_pos','seq_lens_upper_bound_np','return_logprobs'):raise RuntimeError('LightHead runtime runner API changed')
    if 'scheduler_output' not in inspect.signature(old_execute).parameters:raise RuntimeError('LightHead runtime scheduler API changed')
    if not dynamic:
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
        if hasattr(torch.backends.cuda.matmul,'allow_fp16_accumulation'):torch.backends.cuda.matmul.allow_fp16_accumulation=False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    state=dict(runner=None,paths={},dispatch={},m=0,verification=None,policy=Policy(opt['k'],opt['p'],opt['temperature'],dynamic=dynamic,allow_mixed=mixed_prefill),snapshots=None)
    explicit=os.getenv("LIGHTHEAD_EXPLICIT_DIAGNOSTICS")=="1"
    if profile:
        from .profiling import ProfileSamples,install_stock_hooks,profile_stock
        state['profile_samples']=ProfileSamples()
    prev_flush=plugin.flush
    def flush():
        if state['snapshots'] is not None:state['snapshots'].poll(counts)
        prev_flush()
    plugin.flush=flush
    @torch.inference_mode()
    def flush_rpc(reset=False):
        torch.cuda.synchronize()
        if reset:
            if counts.get('lighthead_runtime_bad',0):raise RuntimeError('cannot reset failed audit')
            counts.clear();plugin.STEPS=0
            if profile:state['profile_samples'].reset()
            for p in state['paths'].values():p.reset_stats()
            torch.cuda.synchronize()
        elif mode=='speed':
            for m,bucket in state['dispatch'].items():
                p=state['paths'][bucket]
                routes,selected,fast,candidate_sum,candidate_max=stats_views(p,m)
                for i,v in enumerate(routes.tolist()):counts[f'lighthead_runtime_m{m}_{route_metric(i)}']=v
                for i,c in enumerate([0]+p.native):
                    counts[f'lighthead_runtime_m{m}_cap{c}_selected']=selected[i].item()
                    counts[f'lighthead_runtime_m{m}_cap{c}_fast']=fast[i].item()
                counts[f'lighthead_runtime_m{m}_candidate_sum']=candidate_sum.item();counts[f'lighthead_runtime_m{m}_candidate_max']=candidate_max.item()
        if profile:plugin.LOADED['lighthead_runtime']['profile']=state['profile_samples'].summary()
        prev_flush()
        return dict(mode=mode,scope='timed_waves')
    _flush_worker=flush_rpc
    @functools.wraps(old_load)
    @torch.inference_mode()
    def load(self,*a,**kw):
        out=old_load(self,*a,**kw);state['runner']=self
        state.update(paths={}, dispatch={}, m=0, verification=None, snapshots=None, scratch=None)
        state['policy'].requests.clear()
        if profile:state['profile_samples'].reset()
        plugin.LOADED['lighthead_runtime']=dict(ready=mode=='stock',mode=mode,execution_mode=execution_mode,profile_enabled=profile,graph_memory=graph_memory,padding_enabled=False,paths=[],reference='pytorch_native',lt_native=True,rescore_backend='lt',full_head_audit=full_audit,humming_tune=bool(cfg.get("tuning_plan")),humming_native_path=True,conditional_dispatch=True,multimodel_support=True);flush()
        if mode=='stock':
            if profile:install_stock_hooks(state,self)
            return out
        spec = getattr(self, 'speculative_config', None)
        if spec is not None or getattr(self, 'speculator', None) is not None:
            if profile:raise ValueError('TP1 profiling does not support speculative sampling')
            if public and dynamic and spec is not None:
                prepare_speculative(self, spec)
            elif not public:
                raise RuntimeError('LightHead runtime unsupported speculative configuration; use stock')
            return out
        if (model_state_ok(self.model_state,self.model_config.hf_config) and type(self.sampler) is mod.Sampler
                and (not public or dynamic or getattr(self, 'batch_sharder', None) is None)):
            prepare(self, cfg, self.model, self.model_config,
                    self.model_state.compute_sample_logits, self.sampler.use_fp64_gumbel)
        elif not public:
            raise RuntimeError('LightHead runtime unsupported model/state/layout; use stock')
        else:
            reject_startup(f'unsupported model state or sampler: state={class_name(self.model_state)}, sampler={class_name(self.sampler)}, batch_sharder={class_name(getattr(self,"batch_sharder",None))}')
        if profile:install_stock_hooks(state,self)
        return out

    def prepare_speculative(runner, spec):
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

        if getattr(runner, 'lora_config', None) is not None:
            print('[LightHead] Stock only: unsupported speculative configuration', flush=True)
            return
        if (spec.rejection_sample_method == 'standard'
                and not spec.enable_adaptive_verification
                and type(runner.model_state) is DefaultModelState
                and type(runner.sampler) is mod.Sampler
                and type(runner.rejection_sampler) is RejectionSampler
                and runner.batch_sharder is None):
            state['verification'] = prepare(
                runner, dict(cfg), runner.model, runner.model_config,
                runner.model_state.compute_sample_logits, runner.sampler.use_fp64_gumbel,
                role='target',
            )
        if not draft_enabled(spec):
            return
        from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax
        from lighthead.integration.public_runtime import eligible_runner

        drafter = runner.speculator
        eagle = spec.method == 'eagle3'
        if eagle:
            from vllm.v1.worker.gpu.spec_decode.eagle.speculator import EagleSpeculator
            expected_drafter = EagleSpeculator
        else:
            from vllm.v1.worker.gpu.spec_decode.standalone_ar.speculator import StandaloneARSpeculator
            expected_drafter = StandaloneARSpeculator
        if (type(drafter) is not expected_drafter or drafter.draft_logits is not None
                or drafter.draft_watermarker is not None or drafter.use_local_argmax_reduction
                or drafter.acceptance_estimator is not None):
            return
        reason, max_reqs = eligible_runner(
            runner, verification=False, model_config=drafter.draft_model_config,
            validate_model=not eagle,
        )
        draft_shapes = [m for m in cfg['batch_sizes'] if max_reqs is not None and m <= max_reqs]
        if reason or not draft_shapes:
            print('[LightHead] Speculative draft uses stock projection:', reason or 'no configured draft shape', flush=True)
            return

        model = drafter.model
        if eagle:
            from vllm.model_executor.models.llama_eagle3 import Eagle3LlamaForCausalLM

            if type(model) is not Eagle3LlamaForCausalLM:
                print('[LightHead] Stock only: unsupported EAGLE-3 draft class', flush=True)
                return
            draft_vocab = model.config.draft_vocab_size
            offsets = model.draft_id_to_target_id
            target_vocab = model.config.vocab_size
            if offsets is None and draft_vocab != target_vocab:
                return
            if offsets is not None and (offsets.shape != (draft_vocab,) or offsets.dtype != torch.int64):
                return
            targets = torch.arange(draft_vocab, device=model.lm_head.weight.device)
            if offsets is not None:
                targets = targets + offsets
            if not valid_draft_targets(targets.tolist(), draft_vocab, target_vocab):
                print('[LightHead] Stock only: invalid EAGLE-3 draft vocabulary mapping', flush=True)
                return
            targets = targets.to(torch.int32)

            def stock_projection(hidden_states):
                return model.logits_processor(model.lm_head, hidden_states)

            def stock_draft_tokens(hidden_states):
                return greedy_argmax(drafter.compute_draft_logits(hidden_states, 0))
        else:
            targets = None
            stock_draft_tokens = None

            def stock_projection(hidden_states):
                return drafter.compute_draft_logits(hidden_states, 0)

        projection = prepare(
            runner, dict(cfg, batch_sizes=draft_shapes), model,
            drafter.draft_model_config, stock_projection, False, role='draft',
            draft_targets=targets, stock_draft_tokens=stock_draft_tokens,
        )
        if projection is not None:
            propose = drafter.propose
            sample_draft = drafter.sample_draft

            @functools.wraps(propose)
            def live_propose(*args, **kwargs):
                # vLLM 0.34 passes these flags by keyword in its profiling path.
                if kwargs.get('dummy_run') or kwargs.get('is_profile'):
                    return propose(*args, **kwargs)
                with projection.for_sample():
                    return propose(*args, **kwargs)

            @functools.wraps(sample_draft)
            def sample_greedy_draft(
                hidden_states, sample_src_positions, idx_mapping, temperature, seeds,
                draft_step, draft_logits, spec_step_idx=0, num_steps=1,
            ):
                if (projection.in_sample.get() and draft_logits is None
                        and drafter.acceptance_estimator is None):
                    output = projection.project(hidden_states)
                    if output is not None:
                        return output if eagle else greedy_argmax(output)
                return sample_draft(
                    hidden_states, sample_src_positions, idx_mapping, temperature, seeds,
                    draft_step, draft_logits, spec_step_idx, num_steps,
                )

            drafter.propose = live_propose
            drafter.sample_draft = sample_greedy_draft

    def reject_startup(reason):
        plugin.LOADED['lighthead_runtime']['startup_rejection']=reason
        print(f'[LightHead] Stock only: {reason}',flush=True)
        flush()

    def prepare(runner, cfg, model, mc, stock_projection, fp64, *, role=None, draft_targets=None, stock_draft_tokens=None):
        greedy_logits = role is not None
        row_fallback = role == 'target' and row_fallback_enabled()
        opt = dict(k=1, p=1.0, temperature=1.0) if greedy_logits else cfg['sampler']
        if greedy_logits:
            cfg['sampler'] = opt
        hf = mc.hf_config
        mapped_draft = draft_targets is not None
        issues=[]
        if mapped_draft:
            vocab, hidden = model.config.draft_vocab_size, model.config.hidden_size
            if not (vocab >= 4096 and vocab % 128 == 0 and hidden >= 256 and hidden % 256 == 0):
                issues.append(f'unsupported draft geometry vocab={vocab} hidden={hidden}')
        else:
            problem=model_class_issue(model,hf)
            if problem is not None:
                issues.append(problem);vocab=hidden=None
            else:
                vocab,hidden=validate_config(hf.to_dict());model=head_model(model,hf)
        if get_tensor_model_parallel_world_size()!=1 or get_pp_group().world_size!=1:
            issues.append('expected TP1/PP1')
        if getattr(runner,'lora_config',None) is not None:issues.append('LoRA active')
        if hf.model_type in QWEN4_TYPES and greedy_logits:
            issues.append('Qwen3.8/Qwen4 speculative acceleration is not qualified')
        lm=getattr(model,'lm_head',None);lp=getattr(model,'logits_processor',None);w=getattr(lm,'weight',None)
        gemma_softcap=(hf.model_type in GEMMA4_TYPES and getattr(lp,'soft_cap',None) is not None
                       and public and not greedy_logits and w is not None
                       and w.dtype in (torch.float16,torch.bfloat16)
                       and cfg['variant'] in ('int8_direct',)+tuple(f'progressive_int{b}{suffix}' for b in (5,6,7) for suffix in ('','_one_residual','_two_residuals')))
        if vocab is not None:
            issues.extend(projection_issues(model,hf,lm,lp,shape=(vocab,hidden),vocab=vocab,tp=1,
                model_dtype=mc.dtype,allowed_dtypes=(torch.float16,torch.bfloat16),
                quant_methods=(UnquantizedEmbeddingMethod,UnquantizedLinearMethod),require_tied=not mapped_draft,allow_softcap=gemma_softcap))
        if issues:
            reason=f'unsupported {role or "target"} model/head layout: '+'; '.join(issues)
            if public:
                reject_startup(reason);return None
            raise RuntimeError(reason)
        if w.dtype==torch.bfloat16:
            from lighthead.core.metadata.split_variant import parse_split_variant,validate_variant_dtype
            split=parse_split_variant(cfg['variant'])
            try:validate_variant_dtype(1,'bfloat16',split[0] if split is not None else None,speculative=greedy_logits)
            except ValueError as e:
                reject_startup(str(e));return None
            from lighthead.bounds.bf16 import weight_domain_ok
            if not public or os.getenv('LIGHTHEAD_EXPERIMENTAL_BF16')!='1' or not 2.**-20<=opt['temperature']<=2.**20 or not weight_domain_ok(w):
                print('[LightHead] Stock only: unsupported BF16 arithmetic domain/backend',flush=True);return None
        before=torch.cuda.memory_allocated(w.device);reserved=torch.cuda.memory_reserved(w.device);wh=digest(w)
        def startup_memory():
            free,total=torch.cuda.mem_get_info(w.device)
            return dict(allocated_bytes=torch.cuda.memory_allocated(w.device),reserved_bytes=torch.cuda.memory_reserved(w.device),free_bytes=free,total_bytes=total)
        def report_memory(label):
            snapshot=startup_memory()
            print(f'[LightHead] {label}: '+', '.join(f'{k}={v/1024**3:.2f} GiB' for k,v in snapshot.items()),flush=True)
            return snapshot
        if public:
            from lighthead.integration.public_runtime import asset_for,final_norm,capacities,native_startup,prime_native
            file,asset=asset_for(w,final_norm(model,hf),wh,cfg['asset_cache']);cfg['asset']=str(file)
        else:asset=torch.load(cfg['asset'],map_location='cpu',weights_only=True)
        if not asset.get('data_free') or any(asset['meta'].get(k)!=v for k,v in dict(n=w.shape[0],k=w.shape[1],vocab=w.shape[0],sha256_fp16=wh).items()):raise RuntimeError('asset mismatch')
        projection=F.linear
        softcap=None
        raw_projection=stock_projection
        if gemma_softcap:
            from vllm.model_executor.layers.logits_processor import LogitsProcessor
            from .softcap import Softcap16
            if type(lp) is not LogitsProcessor:
                reject_startup('Gemma softcap requires the exact reviewed LogitsProcessor');return None
            softcap=Softcap16(lp.soft_cap,w.device,w.dtype)
            raw_projection=lambda z: lp._get_logits(z,lm,None)
        projection(torch.zeros((1,w.shape[1]),device=w.device,dtype=w.dtype),w);torch.cuda.synchronize(w.device)
        lib=open_library(Path(cfg['root'])/'lt_build')
        # Native qualification is unchanged by root-stream timing markers.
        key=fingerprint(w,wh,identity_config(dict(cfg,profile=False) if profile else cfg),old_sample,old_runner)
        key['lt_version']=int(lib.lib.hs_version())
        budget=cfg['lt_workspace_mib']*1024**2;algos=cfg['lt_full_algos']
        key['tensor_layout']=dict(shape=list(w.shape),stride=list(w.stride()),dtype=str(w.dtype))
        key['precision']=dict(tf32=torch.backends.cuda.matmul.allow_tf32,fp16_reduced=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,bf16_reduced=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,fp16_accum=getattr(torch.backends.cuda.matmul,'allow_fp16_accumulation',None),matmul_precision=torch.get_float32_matmul_precision())
        key['dispatch_env']={k:v for k,v in os.environ.items() if k.startswith(('CUBLAS_','TORCH_CUBLAS_','PYTORCH_CUDA_','NVIDIA_TF32_','VLLM_MARLIN_'))}
        key['projection_source']=sha(inspect.getsourcefile(stock_projection))
        if softcap is not None:
            key['softcap']=dict(cap=softcap.cap,source=sha(inspect.getsourcefile(type(lp))),adapter=sha(inspect.getsourcefile(type(softcap))))
        if role == 'draft':
            key['model_projection_source'] = sha(inspect.getsourcefile(model.compute_logits))
        key['fp64_gumbel']=bool(fp64)
        key['precision_env']={k:os.getenv(k) for k in ('CUBLAS_WORKSPACE_CONFIG','VLLM_MARLIN_USE_ATOMIC_ADD','VLLM_BATCH_INVARIANT','VLLM_USE_FLASHINFER_SAMPLER','LIGHTHEAD_FORCE_PYTORCH_SAMPLER','NVIDIA_TF32_OVERRIDE')}
        if public:
            startup_shapes={m:capacities(m,cfg['seed_count'],opt['k'],1,speculative=greedy_logits) for m in cfg['batch_sizes']}
            report_memory(f'Native qualification start M={sorted(startup_shapes)}')
            prepared=prime_native(cfg['cache_dir'],key,lib,w,startup_shapes,cfg['seed_count'],cfg['probes'],budget,algos)
            report_memory('Native qualification complete')
        metadata_guard=None
        if public:
            # This is before any persistent LightHead graph capture. Keep the
            # 512-row quantization and certificate math exactly as before.
            from lighthead.core.metadata.memory import MetadataMemoryGuard
            metadata_guard=MetadataMemoryGuard(w.device)
        try:
            h=NativeRescoreHead(w,asset,cfg['variant'],cfg['bound_group'],9,3,cfg['ctas'],'humming',pipeline=cfg['pipeline'],warps=cfg['warps'],seed_backend=cfg['seed_backend'],memory_guard=metadata_guard)
        except ValueError as e:
            if public and w.dtype==torch.bfloat16:
                print(f'[LightHead] Stock only: BF16 metadata rejected: {e}',flush=True);return None
            raise
        h.sample_k=opt['k'];h.softcap=softcap;del asset
        if metadata_guard is not None:
            metadata_guard.checkpoint('complete',force=True,report=True)
            plugin.LOADED['lighthead_runtime']['metadata_memory']=metadata_guard.summary()
            report_memory('Head metadata complete')
        plugin.LOADED['lighthead_runtime']['variant']=cfg['variant']
        if plan_digest(cfg['tuning_plan'])!=cfg['tuning_plan_sha']:raise RuntimeError('tuning plan changed')
        plans=load_plan(cfg['tuning_plan'],h,sha(cfg['asset']),cfg['variant'],cfg['batch_sizes'])
        if public:
            dispatch={};planned_fp64=bool(fp64)
        else:
            if sha(cfg['dispatch_plan'])!=cfg['dispatch_plan_sha']:raise RuntimeError('dispatch plan changed')
            from lighthead.hardware import signature
            dispatch=load_dispatch(cfg['dispatch_plan'],cfg['tuning_plan_sha'],sha(cfg['asset']),live_settings(cfg),cfg['batch_sizes'],hardware=signature())
            planned_fp64=json.loads(Path(cfg['dispatch_plan']).read_text())['fp64_gumbel']
            if planned_fp64!=bool(fp64):print('[dispatch] standalone/live Gumbel precision differs; live audit still required',flush=True)
        startup_check(h,plans);bind(h,plans)
        # Never alias speculative/verification buffers between independently
        # invoked projections. The ordinary TP1 runner owns serial replay.
        compact=compact_memory and role is None and not greedy_logits
        scratch=None
        if public and cfg.get('share_workspace'):
            from lighthead.native.lt_backend.workspace import SharedWorkspace
            scratch=SharedWorkspace(w,max(cfg['batch_sizes']),max(c for cs,_ in startup_shapes.values() for c in cs),budget,dense_scratch=compact)
            h.shared_workspace=scratch
        paths={};qualification={};hits=[];profiled=[];missing=[];checks={};enabled_by_m={};dispatch_by_m={};shape_memory={};replay_probes={};active_rows_checked=[]
        for m in cfg['batch_sizes']:
            if public:
                memory_start=report_memory(f'M={m} Native restore start')
                requested,final=startup_shapes[m]
                backend,q,caps,hit,fresh=native_startup(cfg['cache_dir'],key,lib,w,m,requested,cfg['seed_count'],cfg['probes'],raw_projection,budget,algos,final,prepared=prepared,scratch=scratch)
                if not caps:missing.append(m);continue
                qualification[str(m)]=q;checks[str(m)]=fresh
                (hits if hit else profiled).append(m);entry=None
                dispatch[str(m)]=dict(mode='fixed_capacity',caps=[final])
            else:
                entry=None if mode=='audit' and cfg.get('refresh_qualification') else read_entry(cfg['cache_dir'],key,m,cfg)
                if entry is None and mode=='speed':
                    missing.append(m);continue
                if entry is None:
                    if mode!='audit':raise RuntimeError('LightHead runtime profiler forbidden outside audit')
                    backend,q=qualify(lib,w,m,cfg['capacities'],cfg['seed_count'],cfg['probes'],stock_projection,budget,algos);profiled.append(m)
                else:
                    q=entry['qualification'];hits.append(m);print(f'[runtime] cache hit M={m}; no qualification profiler',flush=True)
                caps=validated_caps(q,m,cfg['capacities'],cfg['seed_count'],cfg['capacity_policy']);qualification[str(m)]=q
                if not caps:
                    if entry is None:backend.close()
                    continue
                if entry is not None:
                    if caps!=entry['selected_caps']:raise RuntimeError('cached capacity mismatch')
                    try:
                        backend,checks[str(m)]=restore(lib,w,m,caps,q,cfg['seed_count'],cfg['probes'],stock_projection,budget,algos)
                    except RuntimeError:
                        revoke(cfg['cache_dir'],key,m);raise
            x=torch.zeros((m,w.shape[1]),device=w.device,dtype=w.dtype)
            # Verify actual stock model-state projection and F.linear on more than one input.
            projection_ok=True
            for z in (x,torch.randn_like(x)*.125):
                actual=stock_projection(z);ref=projection(z,w)
                if softcap is not None:
                    raw=raw_projection(z)
                    if raw.dtype!=ref.dtype or raw.shape!=ref.shape or not torch.equal(raw.view(torch.int16),ref.view(torch.int16)):projection_ok=False
                    ref=softcap.transform(ref)
                if actual.dtype!=ref.dtype or actual.shape!=ref.shape or not torch.equal(actual.view(torch.int16),ref.view(torch.int16)):projection_ok=False
            if not projection_ok:
                if public:
                    backend.close();missing.append(m);print(f'[LightHead] M={m} Stock only: projection mismatch',flush=True);continue
                raise RuntimeError('live stock projection mismatch')
            if compact:
                del actual,ref
                if softcap is not None:del raw
            dispatch_mode,planned=check_choice(dispatch[str(m)],caps)
            enabled=[c for c in planned if c in entry['enabled_caps']] if mode=='speed' and entry is not None else planned
            if not enabled:backend.close();continue
            if dispatch_mode=='shared_if' and len(enabled)>1:
                from lighthead.dispatch.path import probe_pad
                probe_pad(m,enabled,w.shape[0],w.device)
            h.bind_native(backend)
            if dynamic:dispatch_mode='dynamic_if'
            path_options = dict(
                dynamic=True, greedy_logits=greedy_logits, draft_targets=draft_targets,
                stock_draft_tokens=stock_draft_tokens, greedy_target=role == 'target',
                row_fallback=row_fallback,
            ) if dynamic else {}
            if pad_m and not greedy_logits:
                path_options['padding']=True
                if skip_padding_rows and m>1 and m-1 not in paths:path_options['skip_padding_rows']=True
            if query_rescue and not greedy_logits and len(enabled)==1 and m>=16:path_options['query_rescue']=True
            if prune_bounds and len(enabled)==1:path_options['prune_bounds']=True
            if profile:path_options['profile']=True
            if compact:path_options['compact_memory']=True
            if compact:
                # Native recheck graphs are temporary. Return their inactive
                # allocator blocks before building another persistent graph.
                torch.cuda.synchronize(w.device);torch.cuda.empty_cache()
            if public:memory_capture=report_memory(f'M={m} CUDA Graph capture start')
            p=make_path(dispatch_mode,h,x,caps,cfg['seed_count'],cfg['policy'],'legacy',opt['p'],opt['temperature'],fp64,enabled=enabled,**path_options)
            enabled_by_m[str(m)]=enabled
            dispatch_by_m[str(m)]=dict(mode=dispatch_mode,planned=planned,enabled=enabled,conditional_nodes=node_count(dispatch_mode,enabled))
            if greedy_logits:
                p.force.fill_(True)
                try:
                    p.x.copy_(z)
                    p.graph.replay()
                    if mapped_draft:
                        fallback_ok = torch.equal(p.draft_tokens, stock_draft_tokens(z))
                    elif role == 'target':
                        expected = stock_projection(z).argmax(dim=1, keepdim=True)
                        fallback_ok = torch.equal(p.target_tokens, expected.expand_as(p.target_tokens))
                    else:
                        fallback_ok = torch.equal(p.y.view(torch.int16), projection(z, w).view(torch.int16))
                    if int(p.route.item()) != 0 or not fallback_ok:
                        raise RuntimeError(f'LightHead {role} forced fallback failed M={m}')
                finally:
                    p.force.zero_()
                p.graph.replay()
                if mapped_draft:
                    actual = p.draft_tokens
                    expected = stock_draft_tokens(z)
                elif role == 'target':
                    actual = p.target_tokens
                    expected = stock_projection(z).argmax(dim=1, keepdim=True).expand_as(actual)
                else:
                    actual = p.y.argmax(dim=1)
                    expected = stock_projection(z).argmax(dim=1)
                if not torch.equal(actual, expected):
                    raise RuntimeError(f'LightHead {role} greedy projection mismatch M={m}')
            else:
                # Warm fused input gather before the first real decode; no CPU flag reads in replay.
                inds=torch.arange(m,device=w.device,dtype=torch.int64);stage_inputs[(m,)](x,inds,inds,inds,inds,p.x,p.sampler.seeds,p.sampler.pos,p.d,tr.next_power_of_2(p.d),m,getattr(p,'stats_m',None),num_warps=4)
                # Startup-only forced fallback on the exact captured graph.
                p.force.fill_(True)
                try:
                    p.run(z,inds,inds)
                    if int(p.route.item())!=0 or int(p.sampler.route.item())!=3 or not torch.equal(p.y.view(torch.int16),projection(z,w).view(torch.int16)):
                        raise RuntimeError(f'LightHead runtime forced stock fallback failed M={m}')
                    if dynamic:
                        token=p.sampler.token.clone();p.sampler.native(softcap.transform(p.y) if softcap is not None else p.y)
                        if not torch.equal(token,p.sampler.token):raise RuntimeError(f'LightHead dynamic sampler forced fallback token mismatch M={m}')
                finally:p.force.zero_()
                if compact:replay_probes[m]=(z.clone(),p.sampler.token.clone())
                if getattr(p,'active_m',None) is not None:
                    # Reuse the same qualified Q and RNG inputs on both sides.
                    # Probe shrink -> grow across normal (and possible rescue)
                    # routes; no additional graph or full-logit buffer.
                    real=max(1,m//2);probe=z.clone();probe[real:]=probe[0]
                    rng=inds.clone();rng[real:]=rng[0]
                    reference=p.run(probe,rng,rng)[:real].clone()
                    p.stats_m.fill_(real)
                    try:
                        actual=p.run(probe,rng,rng)[:real]
                        if not torch.equal(actual,reference) or bool(p.state['initial'][real:].any()) or bool(p.state['terminal'][real:].any()):
                            raise RuntimeError(f'LightHead active-row replay check failed M={real}, Q={m}')
                    finally:p.stats_m.fill_(m)
                    if not torch.equal(p.run(probe,rng,rng)[:real],reference):
                        raise RuntimeError(f'LightHead active-row grow replay check failed Q={m}')
                    active_rows_checked.append(m)
                    del probe,rng,reference,actual
            p.reset_stats()
            paths[m]=p
            if compact:
                # Release ordinary eager/qualification cache, not live graph
                # storage. Startup only; never call on decode.
                torch.cuda.synchronize(w.device);torch.cuda.empty_cache()
            if public:
                memory_end=report_memory(f'M={m} CUDA Graph ready')
                shape_memory[str(m)]=dict(before_native=memory_start,before_capture=memory_capture,after_capture=memory_end,
                    allocated_delta_bytes=memory_end['allocated_bytes']-memory_start['allocated_bytes'],
                    reserved_delta_bytes=memory_end['reserved_bytes']-memory_start['reserved_bytes'])
        if not paths:
            if public:
                reject_startup(f'no Native-qualified shape; requested={cfg["batch_sizes"]}, missing={missing}');return None
            raise RuntimeError('LightHead runtime no qualified shape/cache hit; run audit first or refresh qualification')
        if compact:
            # Revisit captured graphs in reverse order after the larger shapes
            # have used the same scratch. Recheck native bits and deterministic
            # forced-fallback tokens, then alternate normal replays too. No
            # full-vocabulary result is retained across graph replays.
            normal={}
            for m in reversed(sorted(paths)):
                p=paths[m];z,tokens=replay_probes[m]
                inds=torch.arange(m,device=w.device,dtype=torch.int64)
                p.force.fill_(True)
                try:
                    p.run(z,inds,inds)
                    if int(p.route.item())!=0 or int(p.sampler.route.item())!=3 or not torch.equal(p.y.view(torch.int16),projection(z,w).view(torch.int16)) or not torch.equal(p.sampler.token,tokens):
                        raise RuntimeError(f'LightHead compact graph cross-shape forced fallback mismatch M={m}')
                finally:p.force.zero_()
                p.run(z,inds,inds);normal[m]=p.sampler.token.clone()
            for m in sorted(paths):
                p=paths[m];z,_=replay_probes[m]
                inds=torch.arange(m,device=w.device,dtype=torch.int64);p.run(z,inds,inds)
                if not torch.equal(normal[m],p.sampler.token):
                    raise RuntimeError(f'LightHead compact graph cross-shape normal replay mismatch M={m}')
                p.reset_stats()
            replay_probes.clear();normal.clear()
            plugin.LOADED['lighthead_runtime']['compact_cross_shape_checked_ms']=sorted(paths)
            print(f'[LightHead] compact graph cross-shape checks passed M={sorted(paths)}',flush=True)
        torch.cuda.synchronize(w.device)
        if compact:torch.cuda.empty_cache()
        if public:plugin.LOADED['lighthead_runtime']['graph_memory_final']=report_memory(f'TP1 {graph_memory} graph memory final')
        extra=max(torch.cuda.memory_allocated(w.device)-before,torch.cuda.memory_reserved(w.device)-reserved)
        if isinstance(getattr(runner,'model_memory_usage',None),(int,float)):runner.model_memory_usage+=extra
        if greedy_logits:
            mode_label = ' (greedy token output)' if role == 'target' else ''
            if any(path.rowwise_target for path in paths.values()):
                mode_label += ' (row fallback enabled)'
            print(f'[LightHead] TP1 speculative {role} ready M={sorted(paths)}{mode_label}', flush=True)
            return GreedyProjection(paths, scratch, counts, role)
        state['softcap']=softcap;state['raw_projection']=raw_projection
        plugin.LOADED['lighthead_runtime']['softcap']=softcap.cap if softcap is not None else None
        state['paths']=paths;state['fingerprint']=key;state['scratch']=scratch
        state['dispatch']=dispatch_shapes(paths,padding=pad_m)
        if mode=='speed' and not explicit:state['snapshots']=Snapshots({m:paths[b] for m,b in state['dispatch'].items()})
        plugin.LOADED['lighthead_runtime'].update(padding_enabled=pad_m,mixed_prefill_enabled=mixed_prefill,skip_padding_rows_enabled=skip_padding_rows,query_rescue_ms=[m for m,p in paths.items() if getattr(p,'query_rescue',False)],pruned_bounds_ms=[m for m,p in paths.items() if getattr(p,'prune_bounds',False)],active_rows_checked_ms=active_rows_checked,graph_memory=graph_memory,compact_graph_memory=compact,dispatch_m={str(m):b for m,b in state['dispatch'].items()},capture_memory_by_m=shape_memory)
        if query_rescue or prune_bounds:print(f"[LightHead] TP1 performance query rescue M={plugin.LOADED['lighthead_runtime']['query_rescue_ms']} pruned bounds M={plugin.LOADED['lighthead_runtime']['pruned_bounds_ms']}",flush=True)
        if active_rows_checked:print(f'[LightHead] active-row replay checks passed M={active_rows_checked}',flush=True)
        if public:print(f'[LightHead] TP1 ready M={sorted(paths)}; mode={execution_mode}; padding={pad_m}; mixed_prefill={mixed_prefill}; skip_padding_rows={skip_padding_rows}; Native hits={hits}; fresh={profiled}; no E2E audit',flush=True)
        plugin.LOADED['lighthead_runtime'].update(ready=True,paths=sorted(paths),fingerprint=key,qualification=qualification,selected_caps={str(m):p.native for m,p in paths.items()},additional_bytes=extra,additional_allocated_bytes=torch.cuda.memory_allocated(w.device)-before,additional_reserved_bytes=torch.cuda.memory_reserved(w.device)-reserved,shared_workspace=scratch is not None,shared_workspace_bytes=scratch.bytes if scratch is not None else 0,profiler_qualification=bool(profiled) and (not public),isolated_qualification=public,profiled_ms=profiled,cache_hit_ms=hits,missing_cache_ms=missing,fresh_selected_checks=checks,dynamic_capacity=True,lt_native=True,rescore_backend='lt',full_head_audit=full_audit,humming_tune=bool(cfg.get("tuning_plan")),humming_native_path=True,conditional_dispatch=True,multimodel_support=True,tuned_configs=plans,dispatch_by_m=dispatch_by_m,dispatch_planned_fp64_gumbel=planned_fp64,dispatch_live_fp64_gumbel=bool(fp64),enabled_caps=enabled_by_m,seed_caps={str(m):p.seed_cap for m,p in paths.items()});flush();return None
    @functools.wraps(old_execute)
    def execute(self,*a,**kw):
        state['m'] = 0
        if not dynamic and self is state['runner'] and (mode!='stock' or profile):
            schedule = a[0] if a else kw['scheduler_output']
            state['m'] = state['policy'].update(schedule)
        try:
            return old_execute(self,*a,**kw)
        except BaseException:
            state['m'] = 0
            raise
    def profiled_stock(self,h,ib,grammar,m,reason):
        return profile_stock(state,serving_rows(ib),m,reason,lambda:old_runner(self,h,ib,grammar))
    @functools.wraps(old_runner)
    @torch.inference_mode()
    def runner(self,hidden_states,input_batch,grammar_output):
        m=state['m'];state['m']=0;ib=input_batch
        if mode=='stock' and not profile:return old_runner(self,hidden_states,ib,grammar_output)
        if self is not state['runner'] or torch.cuda.is_current_stream_capturing():return old_runner(self,hidden_states,ib,grammar_output)
        if mode=='stock':
            if profile:return profiled_stock(self,hidden_states,ib,grammar_output,m,'stock' if m else 'stock_non_decode')
            return old_runner(self,hidden_states,ib,grammar_output)
        mixed=m==MIXED_SCHEDULE
        if dynamic or mixed:
            # Only vLLM's actual LM-head rows; never use scheduled prefill tokens.
            m=serving_rows(ib)
        s=self.sampler;bucket=state['dispatch'].get(m);p=state['paths'].get(bucket)
        verification = state['verification']
        if verification is not None:
            if verification_allowed(self, s, ib, grammar_output, m, verification.paths):
                tokens = verification.project(hidden_states[ib.logits_indices])
                if tokens is not None:
                    result = sample_target(tokens, ib, s, self.rejection_sampler.num_speculative_steps)
                    return result, result.num_sampled, result.num_rejected
            return old_runner(self, hidden_states, ib, grammar_output)
        counts[f'lighthead_runtime_seen_m{m}']+=1
        if p is None or not allowed(s,ib,grammar_output,self,opt,mod.Sampler,m,p.capmax if dynamic else None):
            counts[f'lighthead_runtime_bypass_m{m}']+=1
            counts[f'lighthead_runtime_bypass_{"unqualified_shape" if p is None else "request_policy"}_m{m}']+=1
            if profile:return profiled_stock(self,hidden_states,ib,grammar_output,m,'bypass_policy_m0' if not m else 'bypass_unqualified_shape' if p is None else 'bypass_request_policy')
            return old_runner(self,hidden_states,ib,grammar_output)
        h=hidden_states;inds=ib.logits_indices;mapping=ib.expanded_idx_mapping;seeds=s.sampling_states.seeds.gpu;positions=ib.positions
        if h.ndim!=2 or h.shape[-1]!=p.d or h.dtype!=p.x.dtype or h.device!=p.x.device or inds.numel()!=m or mapping.numel()!=m or s.use_fp64_gumbel!=p.sampler.fp64 or not h.is_contiguous() or not all(z.ndim==1 and z.is_contiguous() and z.device==h.device and z.dtype in (torch.int32,torch.int64) for z in (inds,mapping,seeds,positions)):
            counts[f'lighthead_runtime_bypass_m{m}']+=1
            counts[f'lighthead_runtime_bypass_tensor_contract_m{m}']+=1
            if profile:return profiled_stock(self,hidden_states,ib,grammar_output,m,'bypass_tensor_contract')
            return old_runner(self,hidden_states,ib,grammar_output)
        scratch=state.get('scratch')
        if scratch is not None and not scratch.admits(torch.cuda.current_stream(h.device)):
            counts[f'lighthead_runtime_bypass_m{m}']+=1
            counts['lighthead_runtime_workspace_stream_bypass']+=1
            counts[f'lighthead_runtime_bypass_workspace_stream_m{m}']+=1
            if profile:return profiled_stock(self,hidden_states,ib,grammar_output,m,'bypass_workspace_stream')
            return old_runner(self,hidden_states,ib,grammar_output)
        stats_m=getattr(p,'stats_m',None)
        if profile:p.profile_timer.begin()
        if dynamic:
            from lighthead.sampling.kernels import stage_request
            stage_request(h,inds,seeds,mapping,positions,p.x,p.sampler.seeds,p.sampler.pos,p.sampler,s.sampling_states,stats_m)
        else:stage_inputs[(bucket,)](h,inds,seeds,mapping,positions,p.x,p.sampler.seeds,p.sampler.pos,p.d,tr.next_power_of_2(p.d),m,stats_m,num_warps=4)
        if profile:p.profile_timer.staged()
        p.graph.replay()
        counts[f'lighthead_runtime_m{m}_attempted']+=1
        if mixed:counts[f'lighthead_runtime_m{m}_mixed_prefill_attempted']+=1
        if bucket!=m:
            counts[f'lighthead_runtime_m{m}_padded_steps']+=1
            counts[f'lighthead_runtime_m{m}_padding_rows']+=bucket-m
            if getattr(p,'active_m',None) is not None:counts[f'lighthead_runtime_m{m}_skipped_padding_rows']+=bucket-m
        # Only actual requests leave the head; duplicated rows never reach vLLM.
        token=p.sampler.token[:m].clone()
        if mode=='audit' or full_audit:
            ref_logits=self.model_state.compute_sample_logits(p.x);ref_token,ref=old_sample(s,ref_logits.clone(),ib.expanded_idx_mapping,ib.idx_mapping,ib.idx_mapping_np,positions[inds],ib.input_ids[inds],ib.expanded_local_pos,ib.seq_lens_cpu_upper_bound.numpy(),return_logprobs=False)
            actual=p.sampler.materialize(p.keys);bad=int((actual.contiguous().view(torch.int32)!=ref.contiguous().view(torch.int32)).sum().item());tb=int((token.reshape(-1)!=ref_token.reshape(-1)).sum().item());route=int(p.sampler.route.item())
            # Audit membership and retained FP16 bits independently before sampling.
            raw_ref=state['raw_projection'](p.x) if state.get('softcap') is not None else ref_logits
            mask=p.mask();out=p.head_output();take=mask if int(p.route.item()) else torch.ones_like(mask);hb=int((out[take].view(torch.int16)!=raw_ref[take].view(torch.int16)).sum().item());missing=int(((ref_logits>=ref_logits.topk(opt['k'],dim=1).values[:,-1:])&~mask).sum().item()) if int(p.route.item()) else 0
            st=p.state;z=raw_ref.float();kth=raw_ref.topk(opt['k'],dim=1).values[:,-1].float();seed=raw_ref.gather(1,st['seed']).float()
            domain_fallback=st.get('domain_bad') is not None and bool(st['domain_bad'].item())
            if domain_fallback:
                bound=seedbad=seedbits=threshold=listbad=0
                counts['lighthead_runtime_bf16_domain_fallback']+=1
            else:
                bound=int(((z<st['lower'])|(z>st['upper'])|~torch.isfinite(st['lower'])|~torch.isfinite(st['upper'])).sum().item())
                seedbad=int(((seed<st['seed_lower'])|(seed>st['seed_upper'])|~torch.isfinite(st['seed_lower'])|~torch.isfinite(st['seed_upper'])).sum().item())
                seedbits=int((st['seed_values'].to(raw_ref.dtype).contiguous().view(torch.int16)!=seed.to(raw_ref.dtype).contiguous().view(torch.int16)).sum().item())
                threshold=int(((st['threshold']>kth)|~torch.isfinite(st['threshold'])).sum().item());listbad=audit_list(st)
            routebad=int((domain_fallback and int(p.route.item())!=0) or route not in (0,1,2,3,4) or (int(p.route.item())==1 and int(p.bad.item())!=0))
            error=bad+tb+hb+missing+bound+seedbad+seedbits+threshold+listbad+routebad
            cap=int(p.used_capacity[0].item());counts[f'lighthead_runtime_m{m}_cap{cap}_selected']+=1
            if route==0:counts[f'lighthead_runtime_m{m}_cap{cap}_fast']+=1
            counts[f'lighthead_runtime_m{m}_candidate_sum']+=int(p.packed_count.item())
            counts[f'lighthead_runtime_m{m}_candidate_max']=max(counts[f'lighthead_runtime_m{m}_candidate_max'],int(p.packed_count.item()))
            counts[f'lighthead_runtime_m{m}_audited']+=1;counts[f'lighthead_runtime_m{m}_route{route}']+=1;counts['lighthead_runtime_bad']+=error
            for name,val in dict(filter=bad,token=tb,head=hb,missing=missing,bound=bound,seed=seedbad,seedbits=seedbits,threshold=threshold,list=listbad,route=routebad).items():counts['lighthead_runtime_bad_'+name]+=val
            if error:
                revoke(cfg['cache_dir'],state['fingerprint'],m)
                torch.save(dict(hidden=p.x.cpu(),stock=ref_logits.cpu(),stock_filtered=ref.cpu(),actual_filtered=actual.cpu(),token=token.cpu(),ref_token=ref_token.cpu(),keys=p.keys.cpu()),Path(cfg['root'])/'mismatch.pt');flush();raise RuntimeError(f'LightHead runtime mismatch M={m} {bad=} {tb=} {hb=} {missing=} {bound=} {seedbad=} {seedbits=} {threshold=} {listbad=} {routebad=}')
        num_sampled,num_rejected=get_num_sampled_and_rejected(ib.seq_lens.new_ones(ib.num_reqs),ib.seq_lens,ib.cu_num_logits,ib.idx_mapping,s.req_states.prefill_len.gpu)
        result=SamplerOutput(sampled_token_ids=token.view(-1,1),logprobs_tensors=None,num_nans=None,num_sampled=num_sampled,num_rejected=num_rejected,sampling_mask_tensors=None)
        if profile:
            route,values=p.profile_timer.finish(p,m)
            if candidate_oracle:
                # The dense oracle is deliberately outside all event spans.
                from .candidate_oracle import observe
                values.update(observe(p,m,state['raw_projection']))
            state['profile_samples'].add(m,bucket,route,values)
        if not explicit and (mode=='audit' or counts[f'lighthead_runtime_m{m}_attempted']%16==0):flush()
        return result,num_sampled,num_rejected
    GPUModelRunner.load_model=load;GPUModelRunner.execute_model=execute;GPUModelRunner.sample=runner;_installed=True;print('[native qualification] live hook',mode,flush=True)
