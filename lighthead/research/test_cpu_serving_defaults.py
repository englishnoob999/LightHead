"""Final matrix/production parity without GPU or vLLM imports."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from lighthead.integration.defaults import (
    MEASURED_ROUTE_ENV, MTP_TARGET_ENV, SERVING_FAST_DEFAULTS,
    apply_measured_serving_defaults, serving_default_base_bits, serving_spec_max_m, serving_preset_snapshot, resolve_serving_draft_default,
)
from lighthead.research import server_matrix as matrix, server_benchmark as bench
from lighthead.research import verify_serving_defaults as verifier
from lighthead.integration.public_runtime import options
import json


class FinalServingDefaultsTests(unittest.TestCase):
    def test_all_final_cases_match_public_selected_settings(self):
        # Qwen3.8 uses the Qwen4Exp loader in the measured FP16 checkpoint.
        model_types={
            matrix.QWEN35_4B:'qwen3_5', matrix.QWEN35:'qwen3_5_text',
            matrix.QWEN36:'qwen3_5_moe', matrix.QWEN38:'qwen4_exp_text',
            matrix.QWEN4:'qwen4_moe',
        }
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'dataset.jsonl';p.write_text('{}\n')
            a=matrix.parser().parse_args(['--final-qwen','--input-dataset',str(p)])
            cs=matrix.cases(a)
            self.assertEqual(len(cs),20)
            for c in cs:
                with self.subTest(case=c.key):
                    b=bench.parser().parse_args(matrix.command(a,c,Path(d)/c.key)[2:])
                    bench.validate(b)
                    expected=bench.server_env(b,'lighthead',base={})
                    model_type=model_types[c.model]
                    dtype='torch.float16' if c.dtype=='half' else 'torch.bfloat16'
                    method='qwen4_exp_mtp' if c.mtp else 'eagle3' if c.draft else None
                    env=dict(SERVING_FAST_DEFAULTS)
                    auto=apply_measured_serving_defaults(model_type,dtype,c.tp,spec_method=method,env=env)
                    for key in (*MEASURED_ROUTE_ENV.values(),MTP_TARGET_ENV):
                        self.assertEqual(env.get(key,'0'),expected[key],key)
                        self.assertEqual(key in auto,expected[key]=='1')
                    if method is not None:
                        self.assertEqual(env['LIGHTHEAD_SPEC_DRAFT'],expected['LIGHTHEAD_SPEC_DRAFT'])
                        self.assertEqual(env['LIGHTHEAD_SPEC_SPARSE_UNION'],expected['LIGHTHEAD_SPEC_SPARSE_UNION'])
                        if c.tp==2:self.assertEqual(env['LIGHTHEAD_TP2_SPEC_DEVICE_FALLBACK'],expected['LIGHTHEAD_TP2_SPEC_DEVICE_FALLBACK'])
                    elif c.tp==2:self.assertEqual(env['LIGHTHEAD_TP2_DEVICE_FALLBACK'],expected['LIGHTHEAD_TP2_DEVICE_FALLBACK'])
                    bits=7 if c.mtp and c.dtype=='bfloat16' else serving_default_base_bits(model_type,dtype,speculative=method is not None)
                    self.assertEqual(bits,c.bits)
                    # Build the real public options twice, using the final
                    # benchmark's exact env vs no explicit optimization flags.
                    shapes={1:32,(3 if c.mtp else 4):32} if method is not None else None
                    snapshots=[]
                    for is_auto,e in ((False,expected),(True,env)):
                        with patch.dict(os.environ,{**e,'LIGHTHEAD_CACHE_DIR':d},clear=True):
                            kw=dict(default_bits=bits,bf16_mtp=bool(c.mtp and c.dtype=='bfloat16'))
                            if shapes:
                                if is_auto:kw['max_m']=serving_spec_max_m(3 if c.mtp else 4,32,32)
                                cfg=options(c.tp,decode_widths=shapes,**kw)
                            else:cfg=options(c.tp,32,**kw)
                            if e.get(MEASURED_ROUTE_ENV['--bf16-stock-precision'])=='1':
                                cfg['bf16_stock_precision']=True;cfg['pad_m']=False
                            snapshots.append(serving_preset_snapshot(cfg,c.tp,spec_method=method,env=e))
                    self.assertEqual(snapshots[0],snapshots[1])
                    stock=bench.server_env(b,'stock',base=expected)
                    for key in (*MEASURED_ROUTE_ENV.values(),MTP_TARGET_ENV):
                        self.assertNotIn(key,stock)

    def test_mtp_worker_does_not_inherit_early_draft_default(self):
        from lighthead.integration.public_runtime import setup_environment
        with patch.dict(os.environ,{},clear=True):
            setup_environment(False)
            self.assertNotIn("LIGHTHEAD_SPEC_DRAFT",os.environ)
            inherited=dict(os.environ)
        for method in ("mtp","qwen3_5_mtp","qwen4_exp_mtp"):
            for preexisting in (None,"1","0"):
                env=dict(inherited)
                if preexisting is not None:env["LIGHTHEAD_SPEC_DRAFT"]=preexisting
                apply_measured_serving_defaults("qwen4_moe","torch.bfloat16",2,
                                                spec_method=method,env=env)
                self.assertEqual(env["LIGHTHEAD_SPEC_DRAFT"],"0")
                cfg=dict(variant="progressive_int7",batch_sizes=[1,3],seed_count=32)
                self.assertFalse(serving_preset_snapshot(cfg,2,spec_method=method,env=env)["draft"])
        env=dict(inherited)
        resolve_serving_draft_default("eagle3",env)
        self.assertEqual(env["LIGHTHEAD_SPEC_DRAFT"],"1")
        env["LIGHTHEAD_SPEC_DRAFT"]="0"
        resolve_serving_draft_default("eagle3",env)
        self.assertEqual(env["LIGHTHEAD_SPEC_DRAFT"],"0")

    def test_explicit_overrides_and_scope(self):
        off={k:'0' for k in (*MEASURED_ROUTE_ENV.values(),MTP_TARGET_ENV)}
        env=dict(off)
        self.assertEqual(apply_measured_serving_defaults('qwen4_moe','torch.bfloat16',2,env=env),())
        self.assertEqual(env,off)
        env={'LIGHTHEAD_EXPERIMENTAL_BF16_STOCK_PRECISION':'0'}
        apply_measured_serving_defaults('qwen4_moe','torch.bfloat16',2,env=env)
        self.assertNotIn('LIGHTHEAD_EXPERIMENTAL_TP2_EXPLICIT_DENSE_LT',env)
        for key in ('LIGHTHEAD_TP2_QUERY_FALLBACK','LIGHTHEAD_TP2_DEVICE_FALLBACK'):
            env={key:'0'}
            apply_measured_serving_defaults('qwen3_5','torch.float16',2,env=env)
            self.assertNotIn('LIGHTHEAD_EXPERIMENTAL_TP2_DENSE_TOPK_TRITON',env)
        for model,dtype,tp in [('gemma4_text','torch.bfloat16',2),('llama','torch.float16',1),('qwen3_5','torch.bfloat16',2),('qwen3_5','torch.float16',4)]:
            env={}
            self.assertEqual(apply_measured_serving_defaults(model,dtype,tp,env=env),())
            self.assertEqual(env,{})
        env={'LIGHTHEAD_SPLIT_INT8_HIGH_BITS':'5'}
        self.assertEqual(apply_measured_serving_defaults('qwen3_5','torch.float16',1,env=env),())
        env={'LIGHTHEAD_SPEC_DRAFT':'0'}
        apply_measured_serving_defaults('qwen4_moe','torch.bfloat16',2,spec_method='qwen4_exp_mtp',env=env)
        self.assertEqual(env['LIGHTHEAD_SPEC_DRAFT'],'0')

    def test_standalone_benchmark_ablation_cannot_inherit_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'dataset.jsonl';f.write_text('{}\n')
            a=bench.parser().parse_args(['--model',matrix.QWEN35,'--out',d+'/out','--input-dataset',str(f)])
            env=bench.server_env(a,'lighthead',base={})
            self.assertEqual(env['LIGHTHEAD_EXPERIMENTAL_TP1_RADIX_CUTOFF'],'0')
            auto=apply_measured_serving_defaults('qwen3_5','torch.float16',1,env=env)
            self.assertEqual(auto,())
            self.assertEqual(env['LIGHTHEAD_EXPERIMENTAL_TP1_RADIX_CUTOFF'],'0')

    def test_actual_plugin_registration_selects_ordinary_and_spec_defaults(self):
        # Exercise public register()->real lazy load_model()->actual options(),
        # not merely the isolated flag helper. GPU hook itself is mocked.
        import sys
        from types import ModuleType
        from unittest.mock import Mock
        from lighthead.integration import public_runtime as pr
        for method in (None,'eagle3'):
            with self.subTest(method=method),tempfile.TemporaryDirectory() as d:
                class Runner:
                    model_config=SimpleNamespace(dtype='float16',hf_config=SimpleNamespace(model_type='qwen3_5'))
                    speculative_config=None if method is None else SimpleNamespace(
                        method=method,num_speculative_tokens=3)
                    vllm_config=SimpleNamespace(get_decode_cudagraph_query_lens=lambda width:{width:256})
                    def load_model(self):return 'loaded'
                vllm=ModuleType('vllm');vllm.__version__='0.35.0'
                torch=ModuleType('torch');torch.bfloat16='bfloat16';torch.float16='float16'
                dist=ModuleType('vllm.distributed')
                dist.get_tensor_model_parallel_world_size=lambda:1
                dist.get_pp_group=lambda:SimpleNamespace(world_size=1)
                mr=ModuleType('vllm.v1.worker.gpu.model_runner');mr.GPUModelRunner=Runner
                sampler=ModuleType('vllm.v1.worker.gpu.sample.sampler');sampler.Sampler=type('Sampler',(),{})
                hook=Mock()
                modules={'vllm':vllm,'torch':torch,'vllm.distributed':dist,
                    'vllm.v1.worker.gpu.model_runner':mr,'vllm.v1.worker.gpu.sample.sampler':sampler,
                    'lighthead.integration.bootstrap.plugin':SimpleNamespace(install=Mock()),
                    'lighthead.integration.vllm.live':SimpleNamespace(install=hook)}
                with patch.dict(sys.modules,modules),patch.dict(os.environ,{'USE_LIGHTHEAD':'1','LIGHTHEAD_CACHE_DIR':d},clear=True),patch.object(pr,'_registered',False),patch('lighthead.integration.runtime_compat.runner_api_issue',return_value=None),patch.object(pr,'eligible_runner',return_value=(None,256)):
                    pr.register();self.assertEqual(Runner().load_model(),'loaded')
                    cfg=hook.call_args.args[0]
                    self.assertEqual(cfg['variant'],'progressive_int5')
                    self.assertEqual(max(cfg['batch_sizes']),32 if method is None else 128)
                    self.assertEqual(os.environ.get('LIGHTHEAD_EXPERIMENTAL_TP1_RADIX_CUTOFF','0'),'1' if method is None else '0')
                    self.assertEqual(cfg['speculative_runtime'],method is not None)

    def test_mapped_draft_bandwidth_policy(self):
        from lighthead.integration.vllm.mapped_draft import mapped_draft_route_policy
        from lighthead.hardware import theoretical_memory_bandwidth_bytes,cuda_peak_memory_bandwidth_bytes
        import ctypes
        from unittest.mock import Mock
        bw=theoretical_memory_bandwidth_bytes(9000000,384)
        self.assertEqual(bw,864e9)
        self.assertIsNone(theoretical_memory_bandwidth_bytes(0,384))
        def attr(out,key,device):
            out._obj.value={36:9000000,37:384}[key]
            return 0
        driver=SimpleNamespace(cuInit=Mock(return_value=0),
            cuDeviceGet=Mock(return_value=0),cuDeviceGetAttribute=Mock(side_effect=attr))
        with patch.object(ctypes,"CDLL",return_value=driver):
            self.assertEqual(cuda_peak_memory_bandwidth_bytes(0),bw)
        with patch.object(ctypes,"CDLL",side_effect=OSError):
            self.assertIsNone(cuda_peak_memory_bandwidth_bytes(0))
        order,saving,reason=mapped_draft_route_policy(50000,2560,50048,"progressive_int5",bw)
        self.assertEqual(order,("native_compact",))
        self.assertAlmostEqual(saving,203.7037,places=3)
        # Aligned heads use the bandwidth policy; no model-name exception.
        order,saving,reason=mapped_draft_route_policy(32000,4096,32000,"progressive_int5",bw)
        self.assertEqual(order,("native_compact","certified"))
        self.assertLess(saving,300)
        order,saving,reason=mapped_draft_route_policy(32000,4096,32000,"progressive_int5",273e9)
        self.assertEqual(order,("certified","native_compact"))
        self.assertGreater(saving,300)
        order,saving,reason=mapped_draft_route_policy(32000,4096,32000,"progressive_int5",None)
        self.assertEqual(order,("certified","native_compact"))
        self.assertIsNone(saving)

    def test_mapped_draft_defaults_and_route_parity(self):
        from lighthead.integration.vllm.mapped_draft import native_mapped_draft_required
        from lighthead.integration.vllm.speculative import draft_enabled
        self.assertTrue(native_mapped_draft_required(50000,50048))
        self.assertFalse(native_mapped_draft_required(32000,32000))
        spec=SimpleNamespace(method="eagle3",draft_sample_method="greedy",use_local_argmax_reduction=False)
        with patch.dict(os.environ,SERVING_FAST_DEFAULTS,clear=True):
            resolve_serving_draft_default("eagle3")
            self.assertTrue(draft_enabled(spec,tp=1))
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"data";f.write_text("{}\n")
            a=matrix.parser().parse_args(["--final-qwen","--input-dataset",str(f)])
            c=next(c for c in matrix.cases(a) if c.key=="qwen35_4b_spec_tp1")
            p=dict(tp=1,variant="progressive_int5",optimizations={flag:flag in matrix.final_flags(c) for flag in MEASURED_ROUTE_ENV},
                mtp_target=False,flashinfer_sampler=False,mode="performance",shapes=[1,32],
                speculative_method="eagle3",draft=True,target_sampling="stochastic",target_k=20,sparse_union=True)
            base="[LightHead] serving preset rank=0 "+json.dumps(p)+"\n[LightHead] TP1 speculative target_sampling ready M=[1, 32]\n[LightHead] TP1 speculative target_sampling replay M=1\n"
            ready="[LightHead] TP1 speculative draft ready M=[1, 2] (mapped padding logical=50000 physical=50048); native compact M=[1, 2]\n"
            replay="[LightHead] TP1 speculative draft replay M=1 Q=1 mode=native_compact"
            x=verifier.snapshot(a,c,base+ready+replay)
            self.assertTrue(x["evidence"]["draft_native_compact_replay"])
            self.assertTrue(verifier.compare(x,x))
            for bad in (base,base+ready,base+ready+replay.replace("mode=native_compact","mode=certified")):
                with self.assertRaises(ValueError):verifier.snapshot(a,c,bad)

    def test_mtp_verifier_mode_evidence_matches_ranks(self):
        log="\n".join(f"[LightHead] TP2 FP16 MTP verifier rank={r} M=16 route=compact_recovery qualified" for r in (0,1))
        modes=bench.speculative_evidence(log,2)["mtp_verifier_modes_by_rank"]
        self.assertEqual(modes,{"0":{"16":"compact_recovery"},"1":{"16":"compact_recovery"}})
        log=log.replace("rank=1 M=16 route=compact_recovery","rank=1 M=16 route=native_packet")
        modes=bench.speculative_evidence(log,2)["mtp_verifier_modes_by_rank"]
        self.assertNotEqual(modes["0"],modes["1"])

    def test_gpu_verifier_fails_closed_on_missing_or_different_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'data';f.write_text('{}\n')
            a=matrix.parser().parse_args(['--final-qwen','--input-dataset',str(f)])
            c=next(c for c in matrix.cases(a) if c.key=='qwen35_9b_plain_tp2')
            p=dict(tp=2,variant='progressive_int5',optimizations={flag:flag in matrix.final_flags(c) for flag in MEASURED_ROUTE_ENV},
                   mtp_target=False,flashinfer_sampler=False,mode='performance',shapes=[1,32],
                   speculative_method=None,query_mode='direct_fused_global',device_fallback=True)
            marker='\n'.join(f'[LightHead] serving preset rank={r} '+json.dumps(p) for r in (0,1))
            ready='\n'.join(f'[LightHead] TP2 rank={r} ready M=[1, 32]\n[LightHead] TP2 Triton dense Top-k rank={r} qualified N=123 K=32\n[LightHead] TP2 device fallback rank={r} ready M=[1, 32] extra_allocated_bytes=1' for r in (0,1))
            replay='TP2 device fallback replay M=32 Q=32; no CPU decision readback steps=1/1 rows=32/32'
            log='\n'.join((marker,ready,replay))
            x=verifier.snapshot(a,c,log)
            self.assertTrue(verifier.compare(x,x))
            for bad in (log.replace(replay,''),log.replace('rank=1 qualified','rank=0 qualified'),log.replace('preset rank=1','preset rank=0')):
                with self.assertRaises(ValueError):verifier.snapshot(a,c,bad)
            with self.assertRaises(ValueError):verifier.compare(x,{**x,'evidence':{}})
            with self.assertRaises(ValueError):verifier.snapshot(a,c,log.replace('"device_fallback": true','"device_fallback": false'))
            args=bench.parser().parse_args(matrix.command(a,c,Path(d)/'out')[2:])
            args.runtime_defaults=True;args.verify_preset=True
            env=bench.server_env(args,'lighthead',base={'LIGHTHEAD_EXPERIMENTAL_TP2_DENSE_TOPK_TRITON':'1'})
            self.assertEqual({k for k in env if k.startswith('LIGHTHEAD_')},{'LIGHTHEAD_VERIFY_PRESET_REPLAY'})
            self.assertEqual(serving_spec_max_m(3,256,32),96)
            self.assertEqual(serving_spec_max_m(4,256,32),128)


if __name__=='__main__':unittest.main()
