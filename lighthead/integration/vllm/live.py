"""Opt-in vLLM 0.34 V2 integration. Startup uses independent Native qualification; detailed head audit is an explicit diagnostic.
Experimental neutral FP16 TP1 model-family extension; all original live guards remain.
"""
import functools,inspect,os
from pathlib import Path
from lighthead.sampling.policy import Policy,allowed,serving_rows,fixed_mixed_prefill_enabled,resolve_sampling_rows
from lighthead.integration.shape_policy import dispatch_shapes
from lighthead.native.lt_backend.cache import identity_config,revoke
from lighthead.utils.common import sha
_installed=False
_flush_worker=None

def flush_worker(reset=False):
    if _flush_worker is None:
        from lighthead.integration.runtime_compat import missing_hook_reason
        raise RuntimeError('TP1 worker hook not installed: '+missing_hook_reason())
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
    return dict(weight=weight_hash,asset=sha(config['asset']),settings={k:v for k,v in config.items() if k not in ('mode','audit_file','root','serving_auto_flags')},gpu=dict(name=props.name,uuid=str(getattr(props,'uuid','unknown')),sm=list(torch.cuda.get_device_capability(w.device))),torch=str(torch.__version__),torch_git=str(torch.version.git_version),cuda=str(torch.version.cuda),vllm=str(vllm.__version__),triton=str(triton.__version__),humming=str(getattr(humming,'__version__','unknown')),libs=loaded_cuda_libs(),sources=files)

def stats_views(p,m):
    if hasattr(p,'stats_views'):return p.stats_views(m)
    # Historical non-public dispatch paths have exact-M counters only.
    return p.route_counts,p.capacity_counts,p.capacity_fast_counts,p.candidate_sum,p.candidate_max


def route_metric(i,p=None):
    # Dynamic candidate-only rescue and diagnostic dense query rescue use
    # distinct row counters; both retain the same route=5 step accounting.
    if i==7:return 'exact_direct_token_rows' if getattr(p,'direct_token',False) else 'exact_direct_head_rows'
    if i==8:return 'exact_native_union_rows'
    if 9<=i<=13:return ('exact_native_small_steps','exact_native_full_steps','exact_native_small_rows','exact_native_capacity_sum','exact_native_no_rescue_steps')[i-9]
    if i==6:
        sampler=getattr(p,'sampler',None)
        return 'query_candidate_rows' if getattr(sampler,'candidate_query_rescue',False) else 'query_dense_rows'
    return f'route{i}'


class Snapshots:
    def __init__(self,paths):
        import torch
        self.items={m:[torch.empty(stats_views(p,m)[0].numel()+2*(len(p.native)+1)+2,dtype=torch.int64,pin_memory=True),torch.cuda.Event(),False] for m,p in paths.items()};self.paths=paths
    def poll(self,counts):
        for m,(buf,event,pending) in self.items.items():
            if pending and event.query():
                vs=buf.tolist();p=self.paths[m];l=len(p.native)+1;r=stats_views(p,m)[0].numel()
                for i,v in enumerate(vs[:r]):counts[f'lighthead_runtime_m{m}_{route_metric(i,p)}']=v
                for i,c in enumerate([0]+p.native):
                    counts[f'lighthead_runtime_m{m}_cap{c}_selected']=vs[r+i]
                    counts[f'lighthead_runtime_m{m}_cap{c}_fast']=vs[r+l+i]
                counts[f'lighthead_runtime_m{m}_candidate_sum']=vs[-2];counts[f'lighthead_runtime_m{m}_candidate_max']=vs[-1]
                self.items[m][2]=False
            if not self.items[m][2]:
                p=self.paths[m];l=len(p.native)+1
                routes,selected,fast,candidate_sum,candidate_max=stats_views(p,m)
                r=routes.numel();buf[:r].copy_(routes,non_blocking=True);buf[r:r+l].copy_(selected,non_blocking=True);buf[r+l:r+2*l].copy_(fast,non_blocking=True);buf[-2:-1].copy_(candidate_sum,non_blocking=True);buf[-1:].copy_(candidate_max,non_blocking=True);event.record();self.items[m][2]=True

def install(runtime_config):
    global _installed,_flush_worker
    if _installed:return
    import torch,vllm,triton as tr
    import torch.nn.functional as F
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.sample import sampler as mod
    from vllm.v1.sample.ops import topk_topp_sampler as fmod
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState
    from .contract import head_model,validate_config,model_state_ok,model_class_issue,projection_issues,class_name,GEMMA4_TYPES,QWEN4_TYPES
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.distributed import get_tensor_model_parallel_world_size,get_pp_group
    from lighthead.integration.bootstrap import plugin,periodic_diagnostics_enabled
    from .speculative import GreedyProjection, draft_enabled, row_fallback_enabled, valid_draft_targets, verification_issue, qualify_tp1_padding
    from .greedy_target import sample_target
    from lighthead.data.checkpoint_tools.capture import digest
    from lighthead.native.lt_backend.native import open_library
    from lighthead.native.lt_backend.head import NativeRescoreHead
    from lighthead.dispatch.policy import make_path,check_choice,node_count
    from lighthead.sampling.sampler import check_native
    from lighthead.sampling.kernels import stage_inputs
    from lighthead.bounds.directed.audit import audit_list
    cfg=runtime_config
    if not cfg.get('public_startup'):
        raise ValueError('TP1 requires public runtime configuration')
    mode=cfg['mode'];opt=cfg['sampler'];counts=plugin.COUNTS
    dynamic=bool(cfg.get('serving_dynamic'))
    radix_cutoff=os.getenv('LIGHTHEAD_EXPERIMENTAL_TP1_RADIX_CUTOFF')=='1'
    verify_preset_replay=os.getenv('LIGHTHEAD_VERIFY_PRESET_REPLAY')=='1'
    if radix_cutoff and (not dynamic or cfg.get('speculative_runtime') or mode!='speed'):
        raise RuntimeError('TP1 radix cutoff requires ordinary dynamic performance serving')
    full_audit=bool(cfg.get('dev_full_audit'))
    profile=bool(cfg.get('profile'))
    candidate_oracle=os.getenv('LIGHTHEAD_DEV_TP1_CANDIDATE_ORACLE')=='1'
    if candidate_oracle and not profile:
        raise ValueError('candidate oracle requires TP1 diagnostic profiling')
    if profile and (dynamic or full_audit or mode not in ('stock','speed')):
        raise ValueError('TP1 profiling requires ordinary fixed-request diagnostic stock/speed mode')
    execution_mode=cfg.get('execution_mode','strict')
    graph_memory=cfg.get('graph_memory','legacy')
    compact_memory=bool(mode=='speed' and graph_memory=='compact')
    pad_m=bool(mode=='speed' and cfg.get('pad_m') and execution_mode=='performance' and not full_audit)
    mixed_prefill=fixed_mixed_prefill_enabled(cfg)
    skip_padding_rows=bool(pad_m and cfg.get('skip_padding_rows',True))
    rescore_mode=cfg.get('tp1_rescore_mode','native')
    direct_fused=rescore_mode=='direct_fused' and mode=='speed'
    query_rescue=bool(compact_memory and execution_mode=='performance' and cfg.get('tp1_query_rescue',True) and not full_audit)
    prune_bounds=bool(mode=='speed' and execution_mode=='performance' and cfg.get('tp1_prune_bounds',True) and not full_audit and not dynamic)
    if full_audit and (dynamic or mode!='speed'):
        raise RuntimeError('full head audit is TP1 diagnostic speed path only')
    from lighthead.integration.runtime_compat import relaxed_runtime,performance_compatibility,version_issue,configure_reference_sampler,runner_api_issue
    relaxed=relaxed_runtime(cfg)
    compatible=performance_compatibility(cfg)
    issue=version_issue(vllm.__version__,relaxed=compatible)
    if issue:raise RuntimeError(issue)
    if os.getenv('LIGHTHEAD_BASE_MODE')!='stock' or mode not in ('stock','speed'):raise RuntimeError('LightHead runtime requires V2 stock base')
    if not cfg.get('assume_native_rn') or not cfg.get('assume_humming_rn'):raise RuntimeError('read PROOF.md: explicit RN assumptions required')
    if cfg.get('dynamic_capacity') is not True or cfg.get('lt_native') is not True:raise RuntimeError('native rescore config required')
    if cfg.get('multimodel_support') is not True or cfg.get('humming_native_path') is not True or cfg.get('conditional_dispatch') is not True:raise RuntimeError('conditional dispatch config required')
    if not cfg.get('speculative_runtime'):check_native(strict=not relaxed)
    native=fmod.apply_top_k_top_p_pytorch
    old_runner=GPUModelRunner.sample;old_sample=mod.Sampler.sample;old_load=GPUModelRunner.load_model;old_execute=GPUModelRunner.execute_model
    issue=runner_api_issue(GPUModelRunner,mod.Sampler)
    if issue:raise RuntimeError(f'LightHead incompatible vLLM {vllm.__version__}: {issue}')
    # The dynamic same-state harness still uses the paired Native precision
    # contract. Ordinary production serving must remain untouched.
    if not dynamic or os.getenv('LIGHTHEAD_DEV_VERIFY_DYNAMIC')=='1':
        configure_reference_sampler()
    state=dict(runner=None,paths={},dispatch={},m=0,verification=None,policy=Policy(opt['k'],opt['p'],opt['temperature'],dynamic=dynamic,allow_mixed=mixed_prefill),snapshots=None)
    ordinary_profiler=None
    if mode=='speed' and not cfg.get('speculative_runtime') and os.getenv('LIGHTHEAD_ORDINARY_TIMING')=='1':
        if profile or full_audit:
            raise ValueError('run ordinary timing independently of fixed diagnostic profile/full audit')
        from .ordinary_timing import OrdinaryTiming
        ordinary_profiler=OrdinaryTiming(os.getenv('LIGHTHEAD_ORDINARY_TIMING_EVERY','32'))
    seed_comparison=None
    if mode=='speed' and not cfg.get('speculative_runtime') and os.getenv('LIGHTHEAD_SEED_COMPARE')=='1':
        if profile or full_audit:
            raise ValueError('run seed comparison independently of fixed diagnostic profile/full audit')
        from .seed_comparison import SeedComparison
        seed_comparison=SeedComparison.from_env()
    spec_profiler=None
    if cfg.get('speculative_runtime') and mode=='speed' and os.getenv('LIGHTHEAD_SPEC_TIMING')=='1':
        if os.getenv('LIGHTHEAD_SPEC_TARGET_SHADOW')=='1':
            raise ValueError('run spec timing and target shadow independently')
        from .spec_timing import SpecTiming
        spec_profiler=SpecTiming(os.getenv('LIGHTHEAD_SPEC_TIMING_EVERY','32'))

    periodic_diagnostics=periodic_diagnostics_enabled()
    if profile:
        from .profiling import ProfileSamples,install_stock_hooks,profile_stock
        state['profile_samples']=ProfileSamples()
    prev_flush=plugin.flush
    def flush():
        if periodic_diagnostics and state['snapshots'] is not None:state['snapshots'].poll(counts)
        # Bootstrap load_model can flush before this runtime is initialized.
        if ordinary_profiler is not None and 'lighthead_runtime' in plugin.LOADED:
            plugin.LOADED['lighthead_runtime']['ordinary_timing']=ordinary_profiler.summary()
        if seed_comparison is not None and 'lighthead_runtime' in plugin.LOADED:
            plugin.LOADED['lighthead_runtime']['seed_comparison']=seed_comparison.summary()
        prev_flush()
    plugin.flush=flush
    @torch.inference_mode()
    def flush_rpc(reset=False):
        torch.cuda.synchronize()
        if reset:
            if counts.get('lighthead_runtime_bad',0):raise RuntimeError('cannot reset failed audit')
            counts.clear();plugin.STEPS=0
            if profile:state['profile_samples'].reset()
            if ordinary_profiler is not None:ordinary_profiler.reset()
            if seed_comparison is not None:seed_comparison.reset()
            for p in state['paths'].values():p.reset_stats()
            torch.cuda.synchronize()
        elif mode=='speed':
            for m,bucket in state['dispatch'].items():
                p=state['paths'][bucket]
                routes,selected,fast,candidate_sum,candidate_max=stats_views(p,m)
                for i,v in enumerate(routes.tolist()):counts[f'lighthead_runtime_m{m}_{route_metric(i,p)}']=v
                for i,c in enumerate([0]+p.native):
                    counts[f'lighthead_runtime_m{m}_cap{c}_selected']=selected[i].item()
                    counts[f'lighthead_runtime_m{m}_cap{c}_fast']=fast[i].item()
                counts[f'lighthead_runtime_m{m}_candidate_sum']=candidate_sum.item();counts[f'lighthead_runtime_m{m}_candidate_max']=candidate_max.item()
        if profile:plugin.LOADED['lighthead_runtime']['profile']=state['profile_samples'].summary()
        # Bootstrap load_model can flush before this runtime is initialized.
        if ordinary_profiler is not None and 'lighthead_runtime' in plugin.LOADED:
            plugin.LOADED['lighthead_runtime']['ordinary_timing']=ordinary_profiler.summary()
        if seed_comparison is not None and 'lighthead_runtime' in plugin.LOADED:
            plugin.LOADED['lighthead_runtime']['seed_comparison']=seed_comparison.summary()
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
        if seed_comparison is not None:seed_comparison.reset()
        plugin.LOADED['lighthead_runtime']=dict(ready=mode=='stock',mode=mode,execution_mode=execution_mode,profile_enabled=profile,graph_memory=graph_memory,padding_enabled=False,paths=[],reference='pytorch_native',lt_native=True,rescore_backend='lt',full_head_audit=full_audit,humming_tune=bool(cfg.get("tuning_plan")),humming_native_path=True,conditional_dispatch=True,multimodel_support=True);flush()
        if mode=='stock':
            if profile:install_stock_hooks(state,self)
            return out
        spec = getattr(self, 'speculative_config', None)
        if spec is not None or getattr(self, 'speculator', None) is not None:
            if profile:raise ValueError('TP1 profiling does not support speculative sampling')
            if dynamic and spec is not None:
                prepare_speculative(self, spec)
                meta=plugin.LOADED['lighthead_runtime']
                target=meta.get('speculative_target_sampling_shapes',meta.get('speculative_target_shapes',[]))
                draft=meta.get('speculative_draft_shapes',[])
                missing=meta.get('speculative_target_sampling_missing_shapes',meta.get('speculative_target_missing_shapes',[]))
                draft_requested=draft_enabled(spec)
                degraded=not target or bool(missing) or (draft_requested and (not draft or bool(meta.get('speculative_draft_missing_shapes'))))
                print(f'[LightHead] {"WARNING: degraded" if degraded else "ready"} speculative startup summary TP1: target={target} missing={missing}; draft={draft if draft_requested else "Native by design"} missing={meta.get("speculative_draft_missing_shapes",[])}; rejections={ {k:v for k,v in meta.items() if k.endswith("_rejection")} }',flush=True)
            return out
        if (model_state_ok(self.model_state,self.model_config.hf_config,performance=relaxed) and type(self.sampler) is mod.Sampler
                and (dynamic or getattr(self, 'batch_sharder', None) is None)):
            prepare(self, cfg, self.model, self.model_config,
                    self.model_state.compute_sample_logits, self.sampler.use_fp64_gumbel)
        else:
            reject_startup(f'unsupported model state or sampler: state={class_name(self.model_state)}, sampler={class_name(self.sampler)}, batch_sharder={class_name(getattr(self,"batch_sharder",None))}')
        if profile:install_stock_hooks(state,self)
        return out

    def prepare_speculative(runner, spec):
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
        from .speculative import target_configuration_issue,draft_configuration_issue,speculative_api_issue

        def spec_reject(role,reason):
            plugin.LOADED['lighthead_runtime'][f'speculative_{role}_rejection']=reason
            print(f'[LightHead] TP1 speculative {role} Stock only: {reason}',flush=True)
            flush()

        if getattr(runner, 'lora_config', None) is not None:
            spec_reject('target','LoRA active')
            if draft_enabled(spec):spec_reject('draft','LoRA active')
            return
        target_reason=target_configuration_issue(runner,spec,RejectionSampler)
        if target_reason is None and not model_state_ok(runner.model_state,runner.model_config.hf_config,speculative=True):
            target_reason='unsupported model state '+class_name(runner.model_state)
        if target_reason is None and type(runner.sampler) is not mod.Sampler:
            target_reason='unsupported sampler '+class_name(runner.sampler)
        if target_reason is None:target_reason=speculative_api_issue()
        if target_reason is None:
            from .spec_sampling import target_sampling_enabled,target_sampling_k
            target_role='target_sampling' if compatible and target_sampling_enabled() else 'target'
            target_cfg=dict(cfg)
            if target_role=='target_sampling':
                target_cfg['spec_sampling_k']=target_sampling_k(cfg['seed_count'])
            state['verification'] = prepare(
                runner, target_cfg, runner.model, runner.model_config,
                runner.model_state.compute_sample_logits, runner.sampler.use_fp64_gumbel,
                role=target_role,
            )
            if state['verification'] is None:spec_reject('target',plugin.LOADED['lighthead_runtime'].get('startup_rejection','Native qualification did not produce a target path'))
        else:spec_reject('target',target_reason)
        if not draft_enabled(spec):
            if os.getenv('LIGHTHEAD_SPEC_DRAFT')=='1':spec_reject('draft','unsupported draft method, non-greedy sampling or local argmax')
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
        reason=draft_configuration_issue(drafter,expected_drafter)
        if reason:
            spec_reject('draft',reason);return
        reason, max_reqs = eligible_runner(
            runner, verification=False, model_config=drafter.draft_model_config,
            validate_model=not eagle,layout_performance=compatible,
        )
        draft_shapes = [m for m in cfg['batch_sizes'] if max_reqs is not None and m <= max_reqs]
        if reason or not draft_shapes:
            spec_reject('draft',reason or 'no configured draft shape');return

        model = drafter.model
        if eagle:
            from vllm.model_executor.models.llama_eagle3 import Eagle3LlamaForCausalLM

            if type(model) is not Eagle3LlamaForCausalLM:
                spec_reject('draft','unsupported EAGLE-3 draft class '+class_name(model));return
            draft_vocab = model.config.draft_vocab_size
            offsets = model.draft_id_to_target_id
            target_vocab = model.config.vocab_size
            if offsets is None and draft_vocab != target_vocab:
                spec_reject('draft','missing draft-to-target vocabulary mapping');return
            if offsets is not None and (offsets.shape != (draft_vocab,) or offsets.dtype != torch.int64):
                spec_reject('draft','invalid draft vocabulary mapping layout');return
            targets = torch.arange(draft_vocab, device=model.lm_head.weight.device)
            if offsets is not None:
                targets = targets + offsets
            if not valid_draft_targets(targets.tolist(), draft_vocab, target_vocab):
                spec_reject('draft','invalid EAGLE-3 draft vocabulary mapping');return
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

        plugin.LOADED['lighthead_runtime'].pop('startup_rejection',None)
        from .greedy_policy import speculative_greedy_mode,speculative_draft_seed_count
        draft_direct=speculative_greedy_mode('draft',compatible=compatible and mode=='speed',
            fp16=getattr(getattr(getattr(model,'lm_head',None),'weight',None),'dtype',None)==torch.float16,mapped_draft=eagle)=='direct'
        draft_seed_count=speculative_draft_seed_count(cfg['seed_count'],direct=draft_direct)
        draft_cfg=dict(cfg,batch_sizes=draft_shapes,seed_count=draft_seed_count)
        projection=None
        if eagle:
            from .mapped_draft import (mapped_draft_route_policy,prepare_mapped_draft,
                                       NATIVE_COMPACT_BANDWIDTH_THRESHOLD_US)
            from lighthead.hardware import cuda_peak_memory_bandwidth_bytes
            w=model.lm_head.weight
            device_index=w.device.index if w.device.index is not None else torch.cuda.current_device()
            bandwidth=cuda_peak_memory_bandwidth_bytes(device_index)
            order,saving,reason=mapped_draft_route_policy(draft_vocab,int(model.config.hidden_size),
                w.shape[0],draft_cfg['variant'],bandwidth)
            print(f'[LightHead] TP1 draft route policy vocab={draft_vocab} hidden={model.config.hidden_size} '
                  f'variant={draft_cfg["variant"]} peak_bandwidth_GBs={bandwidth/1e9 if bandwidth else None} '
                  f'ideal_saved_us={saving} threshold_us={NATIVE_COMPACT_BANDWIDTH_THRESHOLD_US} '
                  f'preferred={order[0]} reason={reason}',flush=True)
        else:
            order=('certified',)
        why=None
        for route in order:
            if route=='certified':
                projection=prepare(
                    runner,draft_cfg,model,drafter.draft_model_config,
                    stock_projection,False,role='draft',draft_targets=targets,
                    stock_draft_tokens=stock_draft_tokens)
                if projection is not None:break
                why=plugin.LOADED['lighthead_runtime'].get('startup_rejection','certified draft did not qualify')
            else:
                try:
                    projection=prepare_mapped_draft(runner,draft_cfg,model,drafter.draft_model_config,
                        stock_projection,stock_draft_tokens,targets,compatible=compatible)
                except (ValueError,RuntimeError) as exc:
                    why=str(exc)
                    print(f'[LightHead] TP1 speculative draft Native compact unavailable: {why}',flush=True)
                    continue
                meta=plugin.LOADED['lighthead_runtime']
                meta.pop('startup_rejection',None)
                meta['speculative_draft_shapes']=sorted(projection.native)
                meta['speculative_draft_dispatch_m']={str(m):q for m,q in projection.dispatch.items()}
                meta['speculative_draft_missing_shapes']=sorted(set(range(1,max(draft_shapes)+1))-set(projection.native))
                meta['speculative_draft_native_compact_shapes']=sorted(projection.native)
                meta['ready']=True
                flush()
                break
        if projection is not None:
            print(f'[LightHead] TP1 speculative draft selected route={route}',flush=True)
        if projection is None:
            spec_reject('draft',why or plugin.LOADED['lighthead_runtime'].get('startup_rejection','Native qualification did not produce a draft path'));return
        if projection is not None:
            propose = drafter.propose
            sample_draft = drafter.sample_draft
            draft_shadow = os.getenv("LIGHTHEAD_SPEC_TARGET_SHADOW") == "1"
            draft_shadow_rows = draft_shadow_bad = 0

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
                nonlocal draft_shadow_rows,draft_shadow_bad
                if (projection.in_sample.get() and draft_logits is None
                        and drafter.acceptance_estimator is None):
                    probe=None
                    if spec_profiler is not None and getattr(projection,'profile_compatible',True):
                        rows=hidden_states.shape[0]
                        capture=projection.paths.get(projection.dispatch.get(rows))
                        probe=spec_profiler.maybe('draft',rows,capture)
                    output = projection.project(hidden_states)
                    if output is not None:
                        if probe is not None:probe.projected()
                        output=output if eagle else greedy_argmax(output)
                        if probe is not None:
                            return probe.draft(output,lambda:sample_draft(
                                hidden_states,sample_src_positions,idx_mapping,temperature,seeds,
                                draft_step,draft_logits,spec_step_idx,num_steps))
                        if draft_shadow:
                            # Diagnostic only: the original greedy consumer gets
                            # the identical hidden states and request metadata.
                            reference=sample_draft(hidden_states,sample_src_positions,idx_mapping,
                                temperature,seeds,draft_step,draft_logits,spec_step_idx,num_steps)
                            matched=torch.equal(output,reference)
                            draft_shadow_rows+=output.numel()
                            draft_shadow_bad+=int(not matched)
                            # Every step is logged in this untimed audit so the
                            # final snapshot cannot conceal a mismatch.
                            print(f'[LightHead] TP1 speculative draft shadow checked={draft_shadow_rows} mismatch={draft_shadow_bad}',flush=True)
                        return output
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
        spec_sampling=role=='target_sampling'
        row_fallback = role == 'target' and row_fallback_enabled()
        opt = dict(k=1, p=1.0, temperature=1.0) if greedy_logits else cfg['sampler']
        if spec_sampling:
            opt=dict(k=cfg['spec_sampling_k'],p=.95,temperature=.6)
            check_native(strict=False)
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
            problem=model_class_issue(model,hf,performance=compatible)
            if problem is not None:
                issues.append(problem);vocab=hidden=None
            else:
                vocab,hidden=validate_config(hf.to_dict(),performance=compatible);model=head_model(model,hf,performance=compatible)
        if get_tensor_model_parallel_world_size()!=1 or get_pp_group().world_size!=1:
            issues.append('expected TP1/PP1')
        if getattr(runner,'lora_config',None) is not None:issues.append('LoRA active')
        if hidden is not None and greedy_logits and hidden%256:
            issues.append('speculative head requires 256-aligned hidden size')
        if hf.model_type in QWEN4_TYPES and greedy_logits:
            from .speculative import experimental_mtp_target
            if not (role=='target_sampling' and experimental_mtp_target(getattr(runner,'speculative_config',None))):
                issues.append('Qwen3.8/Qwen4 speculative acceleration is not qualified')
        lm=getattr(model,'lm_head',None);lp=getattr(model,'logits_processor',None);w=getattr(lm,'weight',None)
        gemma_softcap=((relaxed or hf.model_type in GEMMA4_TYPES) and getattr(lp,'soft_cap',None) is not None
                       and not greedy_logits and w is not None
                       and w.dtype in (torch.float16,torch.bfloat16)
                       and cfg['variant'] in ('int8_direct',)+tuple(f'progressive_int{b}{suffix}' for b in (5,6,7) for suffix in ('','_one_residual','_two_residuals')))
        if vocab is not None:
            issues.extend(projection_issues(model,hf,lm,lp,shape=(vocab,hidden),vocab=vocab,tp=1,
                model_dtype=mc.dtype,allowed_dtypes=(torch.float16,torch.bfloat16),
                quant_methods=(UnquantizedEmbeddingMethod,UnquantizedLinearMethod),require_tied=not mapped_draft,allow_softcap=gemma_softcap,performance=compatible))
        if issues:
            reason=f'unsupported {role or "target"} model/head layout: '+'; '.join(issues)
            reject_startup(reason);return None
        from lighthead.core.metadata.split_variant import parse_split_variant
        if hidden%256 and parse_split_variant(cfg['variant']) is not None:
            reject_startup('non-256 hidden size requires ordinary progressive screening');return None
        if w.dtype==torch.bfloat16:
            from lighthead.core.metadata.split_variant import validate_variant_dtype
            split=parse_split_variant(cfg['variant'])
            try:validate_variant_dtype(1,'bfloat16',split[0] if split is not None else None,speculative=greedy_logits)
            except ValueError as e:
                reject_startup(str(e));return None
            from lighthead.bounds.bf16 import weight_domain_ok
            from lighthead.integration.runtime_compat import bf16_enabled
            bf16_mtp=bool(cfg.get('bf16_mtp_target') and spec_sampling and compatible)
            if (not bf16_enabled(performance=(relaxed and not greedy_logits) or bf16_mtp)
                    or (bf16_mtp and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction and not cfg.get('bf16_stock_precision'))
                    or not 2.**-20<=opt['temperature']<=2.**20 or not weight_domain_ok(w)):
                reject_startup('unsupported BF16 arithmetic domain/backend');return None
        if direct_fused and (w.dtype!=torch.float16 or greedy_logits or role is not None):
            raise ValueError('TP1 direct_fused requires ordinary FP16 sampling')
        before=torch.cuda.memory_allocated(w.device);reserved=torch.cuda.memory_reserved(w.device);wh=digest(w)
        def startup_memory():
            free,total=torch.cuda.mem_get_info(w.device)
            return dict(allocated_bytes=torch.cuda.memory_allocated(w.device),reserved_bytes=torch.cuda.memory_reserved(w.device),free_bytes=free,total_bytes=total)
        def report_memory(label):
            snapshot=startup_memory()
            print(f'[LightHead] {label}: '+', '.join(f'{k}={v/1024**3:.2f} GiB' for k,v in snapshot.items()),flush=True)
            return snapshot
        from lighthead.integration.public_runtime import asset_for,final_norm,capacities,native_startup,prime_native
        file,asset=asset_for(w,final_norm(model,hf,performance=compatible),wh,cfg['asset_cache']);cfg['asset']=str(file)
        if not asset.get('data_free') or any(asset['meta'].get(k)!=v for k,v in dict(n=w.shape[0],k=w.shape[1],vocab=w.shape[0],sha256_fp16=wh).items()):raise RuntimeError('asset mismatch')
        projection=F.linear
        softcap=None
        raw_projection=stock_projection
        if gemma_softcap:
            from vllm.model_executor.layers.logits_processor import LogitsProcessor
            from .softcap import Softcap16
            if not (isinstance(lp,LogitsProcessor) if relaxed else type(lp) is LogitsProcessor):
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
        startup_shapes={m:capacities(m,cfg['seed_count'],opt['k'],1,speculative=greedy_logits) for m in cfg['batch_sizes']}
        # Optional smaller-N descriptors use the *same* captured M and stock
        # opaque algorithm. A failed optional probe never removes a base cap.
        from lighthead.native.lt_backend.small_native_policy import enabled as small_native_enabled, optional_capacities, rescue_capacities
        from lighthead.integration.defaults import exact_direct_shape
        use_small=small_native_enabled() and mode=='speed' and not full_audit and not candidate_oracle and not greedy_logits and role is None and rescore_mode!='direct_exact'
        optional_by_m={}
        if use_small:
            for m,(base,final) in tuple(startup_shapes.items()):
                if exact_direct_shape(rescore_mode,m,fp16=w.dtype==torch.float16,softcap=softcap is not None):
                    extra=optional_capacities(m,base,final,opt['k'])
                    optional_by_m[m]=extra
                    startup_shapes[m]=(sorted(set(base).union(extra)),final)
        report_memory(f'Native qualification start M={sorted(startup_shapes)}')
        # The strict-first transfer protocol is shared by Native TP1 paths.
        # Keep numerical checks and fresh greedy startup checks unchanged.
        signature_fallback=bool(compatible and mode=='speed' and not direct_fused and not cfg.get('bf16_stock_precision'))
        key['allow_signature_fallback']=signature_fallback
        prepared=prime_native(cfg['cache_dir'],key,lib,w,startup_shapes,cfg['seed_count'],cfg['probes'],budget,algos,allow_signature_fallback=signature_fallback)
        report_memory('Native qualification complete')
        metadata_guard=None
        # This is before any persistent LightHead graph capture. Keep the
        # 512-row quantization and certificate math exactly as before.
        from lighthead.core.metadata.memory import MetadataMemoryGuard
        metadata_guard=MetadataMemoryGuard(w.device)
        try:
            h=NativeRescoreHead(w,asset,cfg['variant'],cfg['bound_group'],9,3,cfg['ctas'],'humming',pipeline=cfg['pipeline'],warps=cfg['warps'],seed_backend=cfg['seed_backend'],memory_guard=metadata_guard)
        except ValueError as e:
            if w.dtype==torch.bfloat16:
                print(f'[LightHead] Stock only: BF16 metadata rejected: {e}',flush=True);return None
            raise
        h.sample_k=opt['k'];h.softcap=softcap;h.configure_initial_norms(not full_audit);del asset
        if radix_cutoff:
            from lighthead.bounds.storage import endpoint_dtype
            from lighthead.native.lt_backend.radix_cutoff import qualify_radix_cutoff
            if role is not None:raise RuntimeError('radix cutoff opt-in is ordinary TP1 only')
            with torch.inference_mode():
                qualified=qualify_radix_cutoff(h.n,endpoint_dtype(w.dtype),w.device)
            if qualified:
                h.lower_cutoff_triton=True
                print(f'[LightHead] TP1 Triton radix cutoff qualified N={h.n} dtype={endpoint_dtype(w.dtype)}',flush=True)
            elif 'LIGHTHEAD_EXPERIMENTAL_TP1_RADIX_CUTOFF' in cfg.get('serving_auto_flags',()):
                print('[LightHead] automatic TP1 radix cutoff qualification failed; retaining Native cutoff',flush=True)
            else:
                raise RuntimeError('TP1 Triton radix cutoff qualification failed')
        from lighthead.native.lt_backend.seed_policy import performance_seed_mode,resolve_seed_mode
        # The legacy explicit direct-fused rescore consumes point seed logits.
        # Native union and interval/compact speculative consumers do not.
        h.performance_seed_mode=performance_seed_mode(enabled=mode=='speed'
            and execution_mode=='performance' and not full_audit and not direct_fused)
        print(f'[LightHead] shared seed bounds mode={h.performance_seed_mode}',flush=True)
        print(f'[LightHead] INT8 norm screening metadata ready={h.norm_int8_metadata is not None} FP32 sparse restore={h.norm_int8_recheck}',flush=True)
        if metadata_guard is not None:
            metadata_guard.checkpoint('complete',force=True,report=True)
            plugin.LOADED['lighthead_runtime']['metadata_memory']=metadata_guard.summary()
            report_memory('Head metadata complete')
        plugin.LOADED['lighthead_runtime'].update(variant=cfg['variant'],hidden_size=h.d,coarse_hidden_size=getattr(h,'coarse_d',h.d))
        plans={};coarse_records={};coarse_tune_root=Path(cfg['cache_dir']).parent/'coarse_tuning'
        from lighthead.tuning import live_coarse
        if (live_coarse.enabled() and role is None and mode=='speed'
                and execution_mode=='performance' and w.dtype==torch.float16
                and not full_audit and not profile and not candidate_oracle):
            # Only the ordinary experimental opt-in path. Tune before the
            # persistent graph arena; default/native qualification is unchanged.
            plans,coarse_records=live_coarse.tune(h,cfg['batch_sizes'],key,coarse_tune_root)
            if plans:
                from lighthead.tuning.runtime import bind
                bind(h,plans)
            plugin.LOADED['lighthead_runtime']['coarse_tuning']=coarse_records
        dispatch={};planned_fp64=bool(fp64)
        # Never alias speculative/verification buffers between independently
        # invoked projections. The ordinary TP1 runner owns serial replay.
        compact=compact_memory and role is None and not greedy_logits
        scratch=None
        if cfg.get('share_workspace'):
            from lighthead.native.lt_backend.workspace import SharedWorkspace
            scratch=SharedWorkspace(w,max(cfg['batch_sizes']),max(c for cs,_ in startup_shapes.values() for c in cs),budget,dense_scratch=compact)
            h.shared_workspace=scratch
        paths={};qualification={};hits=[];profiled=[];missing=[];checks={};enabled_by_m={};dispatch_by_m={};shape_memory={};replay_probes={};active_rows_checked=[]
        for m in cfg['batch_sizes']:
            memory_start=report_memory(f'M={m} Native restore start')
            requested,final=startup_shapes[m]
            backend,q,caps,hit,fresh=native_startup(cfg['cache_dir'],key,lib,w,m,requested,cfg['seed_count'],cfg['probes'],raw_projection,budget,algos,final,prepared=prepared,scratch=scratch,allow_signature_fallback=signature_fallback,optional_caps=optional_by_m.get(m,()))
            if not caps:missing.append(m);continue
            qualification[str(m)]=q;checks[str(m)]=fresh
            (hits if hit else profiled).append(m)
            dispatch[str(m)]=dict(mode='fixed_capacity',caps=[final])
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
                backend.close();missing.append(m);print(f'[LightHead] M={m} Stock only: projection mismatch',flush=True);continue
            if compact:
                del actual,ref
                if softcap is not None:del raw
            dispatch_mode,planned=check_choice(dispatch[str(m)],caps)
            enabled=planned
            if not enabled:backend.close();continue
            h.bind_native(backend)
            if dynamic:dispatch_mode='dynamic_if'
            path_options = dict(
                dynamic=True, greedy_logits=greedy_logits, draft_targets=draft_targets,
                stock_draft_tokens=stock_draft_tokens, greedy_target=role == 'target',
                row_fallback=row_fallback,spec_sampling=spec_sampling,
            ) if dynamic else {}
            if pad_m and not greedy_logits:
                path_options['padding']=True
                if skip_padding_rows and m>1 and m-1 not in paths:path_options['skip_padding_rows']=True
            if direct_fused and not greedy_logits:path_options['direct_fused']=True
            from lighthead.integration.defaults import exact_direct_shape
            if mode=='speed' and not full_audit and not candidate_oracle and not greedy_logits and role is None and exact_direct_shape(rescore_mode,m,
                    fp16=w.dtype==torch.float16,softcap=softcap is not None,signature_fallback=q.get('signature_policy')=='bitwise_fallback'):
                path_options['direct_exact']=True
                path_options['direct_token']=rescore_mode!='direct_exact'
                if path_options['direct_token']:
                    path_options['direct_rescue_caps']=rescue_capacities(caps,final,opt['k'],enabled=use_small)
                if ordinary_profiler is not None:path_options['ordinary_timing']=True
            if spec_sampling and m>1 and os.getenv('LIGHTHEAD_SPEC_TARGET_ROW_RESCUE','1')!='0':
                from lighthead.native.lt_backend.spec_row_rescue import qualify_rescue_size
                q_rescue=qualify_rescue_size(lambda t:projection(t,w),
                    (x,torch.randn_like(x)*.125),opt["k"]) if compatible else 0
                path_options.update(spec_rowwise=True,spec_rescue_q=q_rescue,spec_timing=spec_profiler is not None)
                # Experiment only on large buckets; preserve the existing
                # independently qualified legacy rescue if any new capture fails.
                if q_rescue and m>=64 and os.getenv('LIGHTHEAD_SPEC_MULTI_DENSE_RESCUE')=='1':
                    from lighthead.native.lt_backend.spec_row_rescue import qualify_rescue_sizes
                    from lighthead.native.lt_backend.dense_rescue_policy import qualification_buckets
                    try:
                        qs=qualify_rescue_sizes(lambda t:projection(t,w),
                            (x,torch.randn_like(x)*.125),opt["k"])
                        buckets=qualification_buckets(q_rescue,qs,m)
                        if len(buckets)>1:path_options['spec_rescue_qs']=buckets
                        print(f'[LightHead] TP1 speculative M={m} dense rescue requested Q={buckets}',flush=True)
                    except RuntimeError as exc:
                        # An allocation/unsupported-shape failure in the
                        # optional probe must not discard the legacy path.
                        torch.cuda.synchronize(w.device)
                        torch.cuda.empty_cache()
                        print(f'[LightHead] TP1 speculative M={m} multi dense rescue qualification unavailable: {exc}; keeping Q={q_rescue}',flush=True)
                if (compatible and m>=64 and w.dtype==torch.float16
                        and os.getenv('LIGHTHEAD_SPEC_TILED_SEED')=='1'):
                    path_options['spec_tiled_seed']=True
                if (compatible and m>=64 and w.dtype==torch.float16
                        and os.getenv('LIGHTHEAD_SPEC_TILE_MAX_SEED')=='1'):
                    path_options['spec_tile_max_seed']=True
                    path_options['spec_tile_max_per_tile']=int(os.getenv('LIGHTHEAD_SPEC_TILE_MAX_PER_TILE','1'))
                if compatible and m>=64 and w.dtype==torch.float16 and os.getenv('LIGHTHEAD_SPEC_PRUNE_NATIVE_UNION')=='1':
                    path_options['spec_prune_native_union']=True
                from .spec_sampling import compact_enabled
                use_compact=bool(compatible and compact_enabled(runner))
                stoch_direct=os.getenv('LIGHTHEAD_SPEC_STOCH_DIRECT','1')
                path_options.update(spec_compact=use_compact,
                    spec_candidate_rescue=use_compact and os.getenv('LIGHTHEAD_SPEC_CANDIDATE_RESCUE','1')!='0',
                    spec_direct=use_compact and m>=16 and w.dtype==torch.float16 and stoch_direct!='0',
                    spec_direct_mode='exact' if stoch_direct=='exact' else 'qualified')
            if greedy_logits:
                from .greedy_policy import speculative_greedy_mode,speculative_seed_mode
                greedy_direct=speculative_greedy_mode(role,compatible=compatible and mode=='speed',
                    fp16=w.dtype==torch.float16,mapped_draft=mapped_draft,rows=m)=='direct'
                path_options['greedy_direct']=greedy_direct
                path_options['greedy_seed_mode']=speculative_seed_mode(role,direct=greedy_direct)
                # Explicit legacy draft ablations retain their original mode.
                # Otherwise share the selected seed bound backend at larger M.
                if greedy_direct and not (role=='draft' and 'LIGHTHEAD_SPEC_DRAFT_SEED' in os.environ):
                    selected=resolve_seed_mode(h.performance_seed_mode,m)
                    if h.performance_seed_mode=='native':
                        path_options['greedy_seed_mode']='native'
                    elif selected=='directed':
                        path_options['greedy_seed_mode']='directed'

                if (role=='draft' and mapped_draft and greedy_direct
                        and os.getenv('LIGHTHEAD_SPEC_DRAFT_ROW_RESCUE','1')!='0'
                        and not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
                        and not getattr(torch.backends.cuda.matmul,'allow_fp16_accumulation',False)):
                    from lighthead.native.lt_backend.draft_small_rescue import rescue_q
                    path_options['draft_rescue_q']=rescue_q(m)
            if query_rescue and not greedy_logits and len(enabled)==1 and m>=16:path_options['query_rescue']=True
            if prune_bounds and len(enabled)==1:path_options['prune_bounds']=True
            if profile:path_options['profile']=True
            if compact:path_options['compact_memory']=True
            if compact:
                # Native recheck graphs are temporary. Return their inactive
                # allocator blocks before building another persistent graph.
                torch.cuda.synchronize(w.device);torch.cuda.empty_cache()
            memory_capture=report_memory(f'M={m} CUDA Graph capture start')
            def capture_path(options,check=None):
                def build():
                    path=make_path(dispatch_mode,h,x,caps,cfg['seed_count'],cfg['policy'],'legacy',opt['p'],opt['temperature'],fp64,enabled=enabled,**options)
                    if check is not None:check(path)
                    return path
                while True:
                    try:return build()
                    except Exception as exc:
                        if str(m) not in plans:raise
                        # Remove this M from the mutable bound config map.
                        # Existing captures own their already captured nodes.
                        torch.cuda.synchronize(w.device)
                        print(f'[LightHead] coarse tuning M={m} serving graph rejected: {exc}; retrying default',flush=True)
                        plans.pop(str(m))
                        coarse_records[str(m)]['serving_rejected']=str(exc)[:200]
                        live_coarse.revoke_shape(coarse_tune_root,key,h,m)

            class SpecSamplingQualificationError(RuntimeError):
                pass

            def check_greedy_path(p):
                # Probe each graph against the actual stock consumer, not a
                # rounded indexed dot. Test both normal and forced fallback.
                for probe in (z,torch.randn_like(x)*.125):
                    if mapped_draft:
                        expected=stock_draft_tokens(probe)
                        output=lambda:p.draft_tokens
                    elif role=='target':
                        expected=stock_projection(probe).argmax(dim=1,keepdim=True).expand_as(p.target_tokens)
                        output=lambda:p.target_tokens
                    else:
                        expected=stock_projection(probe).argmax(dim=1)
                        if getattr(p,'spec_compact',False):
                            from lighthead.native.lt_backend.spec_compact_path import materialize,check_results
                            output=lambda:materialize(p).argmax(dim=1)
                            stock=stock_projection(probe)
                            # Verify actual proposals as well as placeholder/bonus.
                            p.spec_next_draft.copy_(stock.argmax(dim=1))
                            p.spec_next_draft[::3]=-1
                        else:output=lambda:p.y.argmax(dim=1)
                    p.force.fill_(True)
                    try:
                        p.x.copy_(probe);p.graph.replay()
                        if int(p.route.item())!=0 or not torch.equal(output(),expected):
                            raise RuntimeError(f'LightHead {role} forced fallback failed M={m}')
                        if (spec_sampling or (role=='draft' and not mapped_draft)) and not torch.equal(p.y.view(torch.int16),projection(probe,w).view(torch.int16)):
                            raise RuntimeError(f'LightHead {role} forced logits fallback failed M={m}')
                    finally:
                        p.force.zero_()
                    p.graph.replay()
                    if not torch.equal(output(),expected):
                        raise RuntimeError(f'LightHead {role} greedy projection mismatch M={m}')
                    if getattr(p,'draft_rescue_q',0):
                        # Force one row through the independent small-M proof
                        # (or original M fallback if ambiguous). A full-force
                        # probe above still requires the original Stock route.
                        p.draft_force_rows[0:1].fill_(True)
                        try:
                            p.graph.replay()
                            if not torch.equal(output(),expected):
                                raise RuntimeError(f'LightHead draft small rescue mismatch M={m}')
                        finally:p.draft_force_rows.zero_()
                    if spec_sampling:
                        from lighthead.native.lt_backend.spec_sampling import validate_sampling_projection
                        stock=stock_projection(probe)
                        actual=materialize(p) if p.spec_compact else p.y
                        if not validate_sampling_projection(stock,actual,p.spec_max_k,support_only=p.spec_rowwise):
                            if p.spec_tile_max_seed or p.spec_tiled_seed:
                                from lighthead.native.lt_backend.spec_qualification import projection_issue
                                print(f'[LightHead] spec seed qualification M={m} direct={p.spec_direct_mode} tile_max={p.spec_tile_max_per_tile}: {projection_issue(stock,actual,p.spec_max_k,p)}',flush=True)
                            raise SpecSamplingQualificationError(f'LightHead {role} candidate/native-filter mismatch M={m}')
                        if p.spec_compact and not check_results(p,stock):
                            raise SpecSamplingQualificationError(f'LightHead {role} compact rejection mismatch M={m}')
                        if p.spec_compact and p.spec_candidate_rescue and bool(p.spec_sampler_rescue_enabled.item()):
                            # Exercise sampler-only rescue with the actual native filter.
                            # This qualification is independent of the head route: if
                            # the installed filter rejects sparse packets, disable only
                            # this optimization and retain the old dense rescue.
                            p.spec_force_sampler[0]=True
                            try:
                                p.graph.replay()
                                actual=materialize(p)
                                if (not validate_sampling_projection(stock,actual,p.spec_max_k,support_only=True)
                                        or not check_results(p,stock)):
                                    p.spec_sampler_rescue_enabled.zero_()
                                    print(f'[LightHead] M={m} candidate sampler rescue disabled: native qualification mismatch',flush=True)
                            finally:p.spec_force_sampler.zero_()
                            p.graph.replay()
                            if not check_results(p,stock):
                                raise SpecSamplingQualificationError(f'LightHead {role} post-rescue qualification mismatch M={m}')
                        if p.spec_rowwise:
                            from lighthead.native.lt_backend.dense_rescue_policy import forced_probe_counts
                            # Exercise mixed rescue at the lower boundary of
                            # each qualified bucket, including the original Q.
                            for count in forced_probe_counts(p.spec_rescue_qs):
                                p.spec_force_rows[:count].fill_(True)
                                try:
                                    p.graph.replay()
                                    actual=materialize(p) if p.spec_compact else p.y
                                    if (not torch.isfinite(actual[:count]).all().item()
                                            or not validate_sampling_projection(stock,actual,p.spec_max_k,support_only=True)
                                            or (p.spec_compact and not check_results(p,stock))):
                                        raise SpecSamplingQualificationError(f'LightHead {role} row rescue mismatch M={m} forced={count}')
                                finally:p.spec_force_rows.zero_()

            if greedy_logits:
                p=None
                try:
                    attempts=[path_options.copy()]
                    if path_options.get('draft_rescue_q'):
                        attempts.append(dict(path_options,draft_rescue_q=0))
                    if path_options.get('spec_rowwise'):
                        if path_options.get('spec_tiled_seed') or path_options.get('spec_tile_max_seed'):
                            # If new seeds move near-cutoff tokens from the
                            # empirical point-rescore route into terminal dots,
                            # try the pre-existing directed interval certificate.
                            # Keep the same strict qualification on all attempts;
                            # if exact mode fails, restore the original selector
                            # AND its original direct mode before other ablations.
                            if path_options.get('spec_direct') and path_options.get('spec_direct_mode')=='qualified':
                                attempts.append(dict(attempts[-1],spec_direct_mode='exact'))
                                if path_options.get('spec_prune_native_union'):
                                    attempts.append(dict(attempts[-1],spec_prune_native_union=False))
                            elif path_options.get('spec_prune_native_union'):
                                attempts.append(dict(attempts[-1],spec_prune_native_union=False))
                            attempts.append(dict(path_options,spec_tiled_seed=False,spec_tile_max_seed=False,spec_prune_native_union=False))
                        elif path_options.get('spec_prune_native_union'):
                            attempts.append(dict(attempts[-1],spec_prune_native_union=False))
                        if path_options.get('spec_rescue_qs'):
                            # Retry the identical legacy path first, before
                            # disabling unrelated compact/direct optimizations.
                            attempts.append(dict(attempts[-1],spec_rescue_qs=()))
                        if path_options.get('spec_candidate_rescue'):
                            attempts.append(dict(attempts[-1],spec_candidate_rescue=False))
                        if path_options.get('spec_direct'):
                            attempts.append(dict(attempts[-1],spec_direct=False))
                        if path_options.get('spec_compact'):
                            if path_options.get('spec_rescue_q'):
                                attempts.append(dict(attempts[-1],spec_rescue_q=0,spec_rescue_qs=()))
                            attempts.append(dict(path_options,spec_compact=False,spec_direct=False,spec_rescue_qs=(),spec_tiled_seed=False,spec_tile_max_seed=False))
                        if path_options.get('spec_rescue_q'):
                            attempts.append(dict(attempts[-1],spec_rescue_q=0,spec_rescue_qs=()))
                        attempts.append(dict(attempts[-1],spec_rowwise=False,spec_rescue_q=0,spec_rescue_qs=()))
                    for attempt_index,attempt in enumerate(attempts):
                        try:
                            p=capture_path(attempt)
                            check_greedy_path(p)
                            break
                        except Exception as exc:
                            if attempt_index+1==len(attempts):raise
                            print(f'[LightHead] TP1 speculative {role} M={m} optimized route unavailable (compact={attempt.get("spec_compact",False)}, direct={attempt.get("spec_direct",False)}, direct_mode={attempt.get("spec_direct_mode","qualified")}, Q={attempt.get("spec_rescue_q",0)}, buckets={attempt.get("spec_rescue_qs",())}, tile_max={attempt.get("spec_tile_max_per_tile",1) if attempt.get("spec_tile_max_seed") else 0}, prune_union={attempt.get("spec_prune_native_union",False)}): {exc}; trying fallback',flush=True)
                            p=None
                            torch.cuda.synchronize(w.device)
                except SpecSamplingQualificationError as exc:
                    print(f'[LightHead] M={m} Stock only: {exc}',flush=True)
                    p=None
                    torch.cuda.synchronize(w.device)
                    h._native_by_m.pop(m).close()
                    missing.append(m);continue
                except Exception as exc:
                    if spec_sampling:
                        # A graph/compiler incompatibility may disable this shape,
                        # not the draft or server. Fatal CUDA faults still propagate
                        # through synchronization before the shape is discarded.
                        print(f'[LightHead] TP1 speculative target_sampling M={m} unavailable: {exc}',flush=True)
                        p=None
                        torch.cuda.synchronize(w.device)
                        h._native_by_m.pop(m).close()
                        missing.append(m);continue
                    if not path_options.get('greedy_direct'):
                        raise
                    # A rejected optimization must not disable a previously
                    # supported shape. Keep the original qualified graph.
                    print(f'[LightHead] TP1 speculative {role} M={m} direct unavailable: {exc}; trying Native',flush=True)
                    p=None
                    torch.cuda.synchronize(w.device)
                    path_options.update(greedy_direct=False,greedy_seed_mode='native',draft_rescue_q=0)
                    p=capture_path(path_options)
                    check_greedy_path(p)
            else:
                def check_direct_path(p):
                    if path_options.get('direct_exact'):
                        from lighthead.native.lt_backend.spec_sampling import topk_equivalent
                        ids=torch.arange(m,device=w.device,dtype=torch.int64)
                        for probe in (x, z):
                            actual=p.run(probe,ids,ids).clone()
                            ref=stock_projection(probe)
                            if int(p.route.item())==1:
                                # Token-only successful rows have no packet.
                                # Independently compare unresolved packets and
                                # then EVERY final sampled token to Stock.
                                pending=~p.sampler.direct_done if p.direct_token else torch.ones(m,device=w.device,dtype=torch.bool)
                                if bool(pending.any().item()) and not topk_equivalent(ref[pending],p.head_output()[pending],opt['k']):
                                    raise RuntimeError('exact direct packet support differs from stock')
                            p.sampler.native(ref)
                            if not torch.equal(actual,p.sampler.token):
                                raise RuntimeError('exact direct token differs from native reference')
                try:
                    try:
                        p=capture_path(path_options,check_direct_path)
                    except Exception as exc:
                        if len(path_options.get('direct_rescue_caps',()))<=1:raise
                        print(f'[LightHead] TP1 M={m} small Native unavailable: {exc}; retaining full-cap rescue',flush=True)
                        p=None;torch.cuda.synchronize(w.device)
                        path_options['direct_rescue_caps']=(final,)
                        p=capture_path(path_options,check_direct_path)
                except Exception as exc:
                    if not path_options.get('direct_exact'):raise
                    print(f'[LightHead] TP1 M={m} exact direct unavailable: {exc}; trying Native union',flush=True)
                    p=None
                    torch.cuda.synchronize(w.device)
                    path_options.pop('direct_exact')
                    path_options.pop('direct_token',None)
                    path_options.pop('direct_rescue_caps',None)
                    path_options.pop('ordinary_timing',None)
                    p=capture_path(path_options)
            enabled_by_m[str(m)]=enabled
            dispatch_by_m[str(m)]=dict(mode=dispatch_mode,planned=planned,enabled=enabled,conditional_nodes=node_count(dispatch_mode,enabled))
            if greedy_logits:
                dispatch_by_m[str(m)].update(greedy_direct=p.greedy_direct,greedy_seed_mode=p.greedy_seed_mode)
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
            memory_end=report_memory(f'M={m} CUDA Graph ready')
            shape_memory[str(m)]=dict(before_native=memory_start,before_capture=memory_capture,after_capture=memory_end,
                    allocated_delta_bytes=memory_end['allocated_bytes']-memory_start['allocated_bytes'],
                    reserved_delta_bytes=memory_end['reserved_bytes']-memory_start['reserved_bytes'])
        if not paths:
            reject_startup(f'no Native-qualified shape; requested={cfg["batch_sizes"]}, missing={missing}');return None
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
        if greedy_logits:
            padding_failures={}
            spec_dispatch=qualify_tp1_padding(paths, stock_projection, role=role,
                stock_draft_tokens=stock_draft_tokens, padding=pad_m, failures=padding_failures)
        torch.cuda.synchronize(w.device)
        if compact:torch.cuda.empty_cache()
        plugin.LOADED['lighthead_runtime']['graph_memory_final']=report_memory(f'TP1 {graph_memory} graph memory final')
        extra=max(torch.cuda.memory_allocated(w.device)-before,torch.cuda.memory_reserved(w.device)-reserved)
        if isinstance(getattr(runner,'model_memory_usage',None),(int,float)):runner.model_memory_usage+=extra
        if greedy_logits:
            mode_label = ' (greedy token output)' if role == 'target' else ''
            if spec_sampling:mode_label=f' (stochastic target, top-k<={opt["k"]}, native rejection)'
            if spec_sampling:
                rescue_ms={m:p.spec_rescue_q for m,p in paths.items() if p.spec_rowwise}
                plugin.LOADED['lighthead_runtime']['speculative_target_sampling_rescue_shapes']=rescue_ms
                print(f'[LightHead] TP1 speculative target_sampling row rescue qualified M:Q={rescue_ms}',flush=True)
                rescue_buckets_ms={m:p.spec_rescue_qs for m,p in paths.items() if p.spec_rowwise}
                plugin.LOADED['lighthead_runtime']['speculative_target_sampling_rescue_buckets']=rescue_buckets_ms
                print(f'[LightHead] TP1 speculative target_sampling dense rescue buckets qualified M:Q={rescue_buckets_ms}',flush=True)
                if rescue_ms:mode_label+=' (row fallback enabled)'
                tiled_seed_ms=[m for m,p in paths.items() if p.spec_tiled_seed]
                plugin.LOADED['lighthead_runtime']['speculative_target_sampling_tiled_seed_shapes']=tiled_seed_ms
                print(f'[LightHead] TP1 speculative target_sampling tiled seed qualified M={tiled_seed_ms}',flush=True)
                tile_max_ms=[m for m,p in paths.items() if p.spec_tile_max_seed]
                plugin.LOADED['lighthead_runtime']['speculative_target_sampling_tile_max_seed_shapes']=tile_max_ms
                prune_union_ms=[m for m,p in paths.items() if p.spec_prune_native_union]
                plugin.LOADED['lighthead_runtime']['speculative_target_sampling_pruned_union_shapes']=prune_union_ms
                print(f'[LightHead] TP1 speculative target_sampling pruned Native union qualified M={prune_union_ms}',flush=True)
                tile_max_counts={m:paths[m].spec_tile_max_per_tile for m in tile_max_ms}
                tile_max_direct={m:paths[m].spec_direct_mode if paths[m].spec_direct else 'off' for m in tile_max_ms}
                print(f'[LightHead] TP1 speculative target_sampling tile-max seed qualified M={tile_max_ms}; per_tile={tile_max_counts}; direct={tile_max_direct}',flush=True)
                compact_ms=[m for m,p in paths.items() if p.spec_compact]
                stoch_direct_ms=[m for m,p in paths.items() if p.spec_direct]
                meta_runtime=plugin.LOADED['lighthead_runtime']
                meta_runtime['speculative_target_sampling_compact_shapes']=compact_ms
                meta_runtime['speculative_target_sampling_direct_shapes']=stoch_direct_ms
                candidate_ms=[m for m in compact_ms if bool(paths[m].spec_sampler_rescue_enabled.item())]
                meta_runtime['speculative_target_sampling_candidate_rescue_shapes']=candidate_ms
                print(f'[LightHead] TP1 speculative target_sampling candidate sampler rescue M={candidate_ms}',flush=True)
                direct_modes={m:paths[m].spec_direct_mode for m in stoch_direct_ms}
                print(f'[LightHead] TP1 speculative target_sampling compact qualified M={compact_ms}; stochastic direct M={stoch_direct_ms}; direct mode={("exact" if os.getenv("LIGHTHEAD_SPEC_STOCH_DIRECT")=="exact" else "qualified")}; direct modes={direct_modes}',flush=True)
                if compact_ms:
                    tie_policies={m:paths[m].spec_native_ties for m in compact_ms}
                    print(f'[LightHead] TP1 speculative target_sampling native tie policy M={tie_policies} (0=all ties, 1=exact K, 2=native tie rescue)',flush=True)
                    mode_label+=' (compact rejection enabled)'
            if any(path.rowwise_target for path in paths.values()):
                mode_label += ' (row fallback enabled)'
            meta=plugin.LOADED['lighthead_runtime']
            direct_ms=sorted(m for m,p in paths.items() if p.greedy_direct)
            meta[f'speculative_{role}_direct_shapes']=stoch_direct_ms if spec_sampling else direct_ms
            meta[f'speculative_{role}_seed_modes']={str(m):p.greedy_seed_mode for m,p in paths.items()}
            meta[f'speculative_{role}_seed_count']=cfg['seed_count']
            if direct_ms:print(f'[LightHead] TP1 speculative {role} seed_count={cfg["seed_count"]}; seed_modes={meta[f"speculative_{role}_seed_modes"]}',flush=True)
            if direct_ms:mode_label+=f' (direct greedy M={direct_ms})'
            if role=='draft':
                rescue_ms={m:p.draft_rescue_q for m,p in paths.items() if getattr(p,'draft_rescue_q',0)}
                meta['speculative_draft_rescue_shapes']=rescue_ms
                print(f'[LightHead] TP1 speculative draft certified row rescue M:Q={rescue_ms}',flush=True)
            meta[f'speculative_{role}_shapes']=sorted(paths)
            meta[f'speculative_{role}_missing_shapes']=sorted(set(cfg['batch_sizes'])-set(paths))
            meta[f'speculative_{role}_signature_fallback_ms']=[m for m in sorted(paths) if qualification[str(m)].get('signature_policy')=='bitwise_fallback']
            meta[f'speculative_{role}_dispatch_m']={str(m):q for m,q in spec_dispatch.items()}
            meta[f'speculative_{role}_padding_rejections']=padding_failures
            print(f'[LightHead] TP1 speculative {role} padding qualified={[(m,q) for m,q in spec_dispatch.items() if m!=q]}',flush=True)
            meta['ready']=True
            print(f'[LightHead] TP1 speculative {role} ready M={sorted(paths)}{mode_label}; missing={meta[f"speculative_{role}_missing_shapes"]}', flush=True)
            flush()
            result=GreedyProjection(paths, scratch, counts, role, dispatch=spec_dispatch)
            result.sampling_k=opt['k'] if spec_sampling else None
            return result
        state['softcap']=softcap;state['raw_projection']=raw_projection
        plugin.LOADED['lighthead_runtime']['softcap']=softcap.cap if softcap is not None else None
        plugin.LOADED['lighthead_runtime']['tp1_rescore_mode']=cfg.get('tp1_rescore_mode','native')
        plugin.LOADED['lighthead_runtime']['dynamic_sampling']=dynamic
        plugin.LOADED['lighthead_runtime']['direct_fused_ms']=[m for m,p in paths.items() if getattr(p,'direct_fused',False)]
        plugin.LOADED['lighthead_runtime']['direct_exact_ms']=[m for m,p in paths.items() if getattr(p,'direct_exact',False)]
        plugin.LOADED['lighthead_runtime']['direct_token_ms']=[m for m,p in paths.items() if getattr(p,'direct_token',False)]
        plugin.LOADED['lighthead_runtime']['direct_rescue_caps']={str(m):list(p.direct_rescue_caps) for m,p in paths.items() if getattr(p,'direct_token',False)}
        print(f"[LightHead] TP1 Native rescue capacities={plugin.LOADED['lighthead_runtime']['direct_rescue_caps']}",flush=True)
        plugin.LOADED['lighthead_runtime']['seed_modes']={str(m):resolve_seed_mode(h.performance_seed_mode,m) for m in paths}
        print(f"[LightHead] TP1 exact direct M={plugin.LOADED['lighthead_runtime']['direct_exact_ms']}; token certificate M={plugin.LOADED['lighthead_runtime']['direct_token_ms']}; seed modes={plugin.LOADED['lighthead_runtime']['seed_modes']}",flush=True)
        state['paths']=paths;state['fingerprint']=key;state['scratch']=scratch
        state['dispatch']=dispatch_shapes(paths,padding=pad_m)
        if mode=='speed' and periodic_diagnostics:state['snapshots']=Snapshots({m:paths[b] for m,b in state['dispatch'].items()})
        from lighthead.bounds.screening.sparse_union import enabled as sparse_union_enabled
        plugin.LOADED['lighthead_runtime']['sparse_union']=bool(sparse_union_enabled())
        plugin.LOADED['lighthead_runtime']['query_candidate_rescue_ms']=[
            m for m,p in paths.items() if p.query_rescue and p.sampler.candidate_query_rescue]
        if periodic_diagnostics and dynamic:
            print('[LightHead] serving diagnostics enabled (dynamic graph unchanged)',flush=True)
        plugin.LOADED['lighthead_runtime'].update(padding_enabled=pad_m,mixed_prefill_enabled=mixed_prefill,skip_padding_rows_enabled=skip_padding_rows,query_rescue_ms=[m for m,p in paths.items() if getattr(p,'query_rescue',False)],pruned_bounds_ms=[m for m,p in paths.items() if getattr(p,'prune_bounds',False)],active_rows_checked_ms=active_rows_checked,graph_memory=graph_memory,compact_graph_memory=compact,dispatch_m={str(m):b for m,b in state['dispatch'].items()},capture_memory_by_m=shape_memory)
        if query_rescue or prune_bounds:print(f"[LightHead] TP1 performance query rescue M={plugin.LOADED['lighthead_runtime']['query_rescue_ms']} pruned bounds M={plugin.LOADED['lighthead_runtime']['pruned_bounds_ms']}",flush=True)
        if active_rows_checked:print(f'[LightHead] active-row replay checks passed M={active_rows_checked}',flush=True)
        print(f'[LightHead] TP1 ready M={sorted(paths)}; mode={execution_mode}; padding={pad_m}; mixed_prefill={mixed_prefill}; skip_padding_rows={skip_padding_rows}; Native hits={hits}; fresh={profiled}; no E2E audit',flush=True)
        active_plans={str(m):plans[str(m)] for m in paths if str(m) in plans}
        for m,record in coarse_records.items():record['serving_selected']=m in active_plans
        plugin.LOADED['lighthead_runtime'].update(ready=True,paths=sorted(paths),fingerprint=key,qualification=qualification,native_signature_fallback_ms=[m for m in sorted(paths) if qualification[str(m)].get('signature_policy')=='bitwise_fallback'],selected_caps={str(m):p.native for m,p in paths.items()},additional_bytes=extra,additional_allocated_bytes=torch.cuda.memory_allocated(w.device)-before,additional_reserved_bytes=torch.cuda.memory_reserved(w.device)-reserved,shared_workspace=scratch is not None,shared_workspace_bytes=scratch.bytes if scratch is not None else 0,profiler_qualification=False,isolated_qualification=True,profiled_ms=profiled,cache_hit_ms=hits,missing_cache_ms=missing,fresh_selected_checks=checks,dynamic_capacity=True,lt_native=True,rescore_backend='lt',full_head_audit=full_audit,humming_tune=bool(active_plans),humming_native_path=True,conditional_dispatch=True,multimodel_support=True,tuned_configs=active_plans,dispatch_by_m=dispatch_by_m,dispatch_planned_fp64_gumbel=planned_fp64,dispatch_live_fp64_gumbel=bool(fp64),enabled_caps=enabled_by_m,seed_caps={str(m):p.seed_cap for m,p in paths.items()});flush();return None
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
        m,mixed=resolve_sampling_rows(m,ib,dynamic=dynamic)
        s=self.sampler;bucket=state['dispatch'].get(m);p=state['paths'].get(bucket)
        verification = state['verification']
        if verification is not None:
            sampling_k=verification.sampling_k
            reason=verification_issue(self,s,ib,grammar_output,m,verification.paths,
                                      dispatch=verification.dispatch,sampling_k=sampling_k)
            if reason is None:
                if sampling_k is not None:
                    from .spec_sampling import native_verify,get_compact_metadata
                    st=s.sampling_states
                    sample_hidden=hidden_states[ib.logits_indices]
                    sampling=(ib.expanded_idx_mapping,st.top_k.gpu,st.top_p.gpu,st.temperature.gpu)
                    capture=verification.paths[verification.dispatch[m]]
                    probe=(spec_profiler.maybe('target',m,capture) if spec_profiler is not None
                           and ib.num_draft_tokens else None)
                    if getattr(capture,'spec_compact',False):
                        sampling+=get_compact_metadata(self,ib)
                    logits=verification.project(sample_hidden,sampling=sampling)
                    if logits is not None:
                        if probe is not None:probe.projected()
                        result=native_verify(self,logits,ib,sample_hidden,counts)
                        return probe.target(self,ib,sample_hidden,result) if probe is not None else result
                else:
                    tokens = verification.project(hidden_states[ib.logits_indices])
                    if tokens is not None:
                        result = sample_target(tokens, ib, s, self.rejection_sampler.num_speculative_steps)
                        return result, result.num_sampled, result.num_rejected
            else:verification.bypass(m,reason)
            return old_runner(self, hidden_states, ib, grammar_output)
        if cfg.get('speculative_runtime'):
            return old_runner(self,hidden_states,ib,grammar_output)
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
        if verify_preset_replay and not state.get('preset_replay_observed'):
            state['preset_replay_observed']=True
            print(f'[LightHead] TP1 ordinary preset replay M={m} Q={bucket}',flush=True)
        if ordinary_profiler is not None:
            ordinary_profiler.observe(p,m)
        counts[f'lighthead_runtime_m{m}_attempted']+=1
        if mixed:counts[f'lighthead_runtime_m{m}_mixed_prefill_attempted']+=1
        if bucket!=m:
            counts[f'lighthead_runtime_m{m}_padded_steps']+=1
            counts[f'lighthead_runtime_m{m}_padding_rows']+=bucket-m
            if getattr(p,'active_m',None) is not None:counts[f'lighthead_runtime_m{m}_skipped_padding_rows']+=bucket-m
        # Only actual requests leave the head; duplicated rows never reach vLLM.
        token=p.sampler.token[:m].clone()
        if full_audit:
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
        # Disjoint diagnostic buffers; run only after the live token and all
        # candidate/statistics readers are finished. Never replace the token.
        if seed_comparison is not None:seed_comparison.observe(p,m)
        if periodic_diagnostics and counts[f'lighthead_runtime_m{m}_attempted']%16==0:flush()
        return result,num_sampled,num_rejected
    GPUModelRunner.load_model=load;GPUModelRunner.execute_model=execute;GPUModelRunner.sample=runner;_installed=True;print('[native qualification] live hook',mode,flush=True)
