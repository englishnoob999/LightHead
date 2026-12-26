"""CPU tests for the deployment/verification boundary. CUDA paths require hardware."""
import json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch,Mock
from lighthead.integration.public_runtime import options,capacities,tp2_capacities,native_key,recoverable_native,native_startup,prime_native
from lighthead.research.serving_eval import compare,verify_run
from lighthead.utils.common import write

class PublicRuntimeTests(unittest.TestCase):
    def test_default_config_and_separate_cache(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'LIGHTHEAD_CACHE_DIR':d},clear=True):
            c=options(1);self.assertEqual(c['mode'],'speed');self.assertEqual(c['batch_sizes'],list(range(1,17)));self.assertTrue(c['public_startup']);self.assertIsNone(c['dispatch_plan']);self.assertIsNone(c['tuning_plan']);self.assertTrue(c['cache_dir'].endswith('native_startup'));self.assertNotIn('evidence',c);self.assertNotIn('audit_file',c)
    def test_reference_mode_requires_explicit_dev_directory(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'LIGHTHEAD_CACHE_DIR':d,'LIGHTHEAD_DEV_REFERENCE':'1'},clear=True):
            self.assertEqual(options(2)['mode'],'speed')
            os.environ['LIGHTHEAD_DEV_DIAGNOSTICS_DIR']=d+'/dev';self.assertEqual(options(2)['mode'],'stock')
    def test_bf16_mtp_opt_in_and_variant(self):
        from types import SimpleNamespace as NS
        from lighthead.integration.vllm.speculative import bf16_mtp_target_enabled
        spec=NS(method='qwen4_exp_mtp',draft_sample_method='greedy',rejection_sample_method='standard',enable_adaptive_verification=False)
        for tp in (1,2):
            with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'LIGHTHEAD_CACHE_DIR':d,'LIGHTHEAD_EXPERIMENTAL_MTP_TARGET':'1','LIGHTHEAD_PROGRESSIVE_BASE_BITS':'7'},clear=True):
                self.assertTrue(bf16_mtp_target_enabled(spec,'torch.bfloat16',tp=tp,performance=True))
                self.assertFalse(bf16_mtp_target_enabled(spec,'torch.float16',tp=tp,performance=True))
                self.assertFalse(bf16_mtp_target_enabled(spec,'torch.bfloat16',tp=tp,performance=False))
                c=options(tp,decode_widths={3:32,1:32},default_bits=7,bf16_mtp=True)
                self.assertEqual(c['variant'],'progressive_int7')
                self.assertTrue(c['bf16_mtp_target'])
                with self.assertRaises(ValueError):options(tp,decode_widths={3:32,1:32})
                os.environ['LIGHTHEAD_SPEC_TARGET_SAMPLING']='greedy'
                self.assertFalse(bf16_mtp_target_enabled(spec,'torch.bfloat16',tp=tp,performance=True))
                os.environ['LIGHTHEAD_SPEC_TARGET_SAMPLING']='stochastic'
                os.environ['LIGHTHEAD_EXPERIMENTAL_MTP_TARGET']='0'
                self.assertFalse(bf16_mtp_target_enabled(spec,'torch.bfloat16',tp=tp,performance=True))

    def test_caps_and_seed(self):
        for tp in (1,2):
            for m in range(1,17):
                caps,final=capacities(m,32,20,tp);self.assertIn(final,caps);self.assertGreaterEqual(max(caps),32*m);self.assertLessEqual(len(caps),2)
        self.assertEqual(capacities(1,32,20,1),([64,192],192));self.assertEqual(capacities(8,32,20,2),([256,512],512))
        self.assertNotEqual(native_key({'a':1},1,[64,192]),native_key({'a':1},2,[64,192]))
    def test_tp2_reference_geometry_and_adaptive_override(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'LIGHTHEAD_CACHE_DIR':d},clear=True):
            cfg=options(2,1);self.assertEqual(tp2_capacities(1,cfg),([64,256],256))
            cfg=options(2,8);self.assertEqual(tp2_capacities(1,cfg),([64,1024],1024));self.assertEqual(tp2_capacities(8,cfg),([256,1024],1024))
            os.environ['LIGHTHEAD_TP2_CAPACITY_POLICY']='adaptive';cfg=options(2,8);self.assertEqual(tp2_capacities(1,cfg),([64,256],256));self.assertEqual(tp2_capacities(8,cfg),([256,512],512))
            os.environ['LIGHTHEAD_TP2_CAPACITY']='768';cfg=options(2,8);self.assertEqual(tp2_capacities(8,cfg),([256,768],768))
            os.environ['LIGHTHEAD_TP2_CAPACITY']='64';self.assertRaises(ValueError,options,2,8)
    def test_tp2_profile_developer_only(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'LIGHTHEAD_CACHE_DIR':d,'LIGHTHEAD_DEV_TP_PROFILE':'1','LIGHTHEAD_DEV_TP2_ASSETS':'old'},clear=True):
            c=options(2);self.assertFalse(c['profile']);self.assertIsNone(c['tp2_assets_override'])
            os.environ['LIGHTHEAD_DEV_DIAGNOSTICS_DIR']=d+'/run';c=options(2);self.assertTrue(c['profile']);self.assertEqual(c['tp2_assets_override'],'old');self.assertTrue(options(1)['profile'])
    def test_tp2_query_seed_ablations_preserved(self):
        for seed_mode in ('native','rowwise','rowwise_splitk'):
            with self.subTest(seed_mode=seed_mode), tempfile.TemporaryDirectory() as d, patch.dict(os.environ,{'LIGHTHEAD_CACHE_DIR':d,'LIGHTHEAD_TP2_QUERY_MODE':'direct_fused','LIGHTHEAD_TP2_SEED_MODE':seed_mode},clear=True):
                c=options(2,8)
                self.assertEqual(c['strategy'],'full_gather_graph')
                self.assertTrue(c['tp2_query_fallback'])
                self.assertEqual(c['tp2_seed_mode'],seed_mode)
    def test_tp2_bench_geometry(self):
        from lighthead.research.serving_eval import parser
        from lighthead.integration.vllm.offline import engine_args
        a=vars(parser(False).parse_args(['--tp','2','--tp-profile','--tp2-capacity','1024']));a.update(concurrency=8,model='test')
        self.assertTrue(a['tp_profile']);self.assertEqual(a['tp2_capacity'],1024)
        self.assertEqual(engine_args(a,2)['max_model_len'],1024)
        a['max_model_len']=8192;self.assertEqual(engine_args(a,2)['max_model_len'],8192)
    def test_bootstrap_public_opt_in_only(self):
        from lighthead.integration.bootstrap import register
        with patch.dict(os.environ,{},clear=True),patch('lighthead.integration.public_runtime.register') as hook:
            register();hook.assert_not_called();os.environ['LIGHTHEAD_ENABLED']='1';register();hook.assert_called_once()
    def test_explicit_plugin_selection_and_disable(self):
        from lighthead.integration.bootstrap import register
        with patch.dict(os.environ,{'VLLM_PLUGINS':'other,lighthead'},clear=True),patch('lighthead.integration.public_runtime.register') as hook:
            register();hook.assert_called_once()
            os.environ['LIGHTHEAD_ENABLED']='0';register();hook.assert_called_once()
        with patch.dict(os.environ,{'VLLM_PLUGINS':'other'},clear=True),patch('lighthead.integration.public_runtime.register') as hook:
            register();hook.assert_not_called()

    def test_use_lighthead_opt_in_and_legacy_compatibility(self):
        from lighthead.evaluate import parser
        from lighthead.integration.bootstrap import register, rn_assumptions_accepted

        legacy = {'LIGHTHEAD_ENABLED': '1', 'LIGHTHEAD_ACCEPT_RN_ASSUMPTIONS': '1'}
        for env, expected in (({'USE_LIGHTHEAD': '1'}, True),
                              (legacy, True),
                              ({**legacy, 'USE_LIGHTHEAD': '0', 'LIGHTHEAD_PLUGIN_CONFIG': 'unused.json'}, False),
                              ({}, False)):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True), \
                    patch('lighthead.integration.public_runtime.register') as hook:
                register()
                self.assertEqual(hook.called, expected)
                self.assertEqual(rn_assumptions_accepted(), expected)
                self.assertEqual(parser().parse_args([]).assume_rn, expected)

    def test_serving_and_verification_environment_are_separate(self):
        from lighthead.integration.public_runtime import setup_environment,VERIFICATION_ENV
        with patch.dict(os.environ,{},clear=True):
            setup_environment(False)
            self.assertEqual(os.environ['VLLM_USE_FLASHINFER_SAMPLER'],'0')
            self.assertNotIn('LIGHTHEAD_SPEC_DRAFT',os.environ)
            for k in ('LIGHTHEAD_SPEC_SPARSE_UNION','LIGHTHEAD_TP2_DEVICE_FALLBACK','LIGHTHEAD_TP2_SPEC_DEVICE_FALLBACK'):
                self.assertEqual(os.environ[k],'1')
            self.assertNotIn('CUBLAS_WORKSPACE_CONFIG',os.environ)
            self.assertNotIn('VLLM_MARLIN_USE_ATOMIC_ADD',os.environ)
            with self.assertRaisesRegex(RuntimeError,'verification requires'):setup_environment(True)
        with patch.dict(os.environ,VERIFICATION_ENV,clear=True):
            setup_environment(True)
            self.assertEqual(dict(os.environ),VERIFICATION_ENV)
        with patch.dict(os.environ,{'CUBLAS_WORKSPACE_CONFIG':':16:8','VLLM_MARLIN_USE_ATOMIC_ADD':'1'},clear=True):
            setup_environment(False)
            self.assertEqual(os.environ['CUBLAS_WORKSPACE_CONFIG'],':16:8')
            self.assertEqual(os.environ['VLLM_MARLIN_USE_ATOMIC_ADD'],'1')

    def test_production_defaults_and_overrides(self):
        from lighthead.integration.public_runtime import setup_environment
        from lighthead.integration.defaults import serving_default_base_bits,serving_recovery_min_bytes
        with patch.dict(os.environ,{'VLLM_USE_FLASHINFER_SAMPLER':'1','LIGHTHEAD_TP2_DEVICE_FALLBACK':'0'},clear=True):
            setup_environment(False)
            self.assertEqual(os.environ['VLLM_USE_FLASHINFER_SAMPLER'],'1')
            self.assertEqual(os.environ['LIGHTHEAD_TP2_DEVICE_FALLBACK'],'0')
            self.assertNotIn('LIGHTHEAD_SPEC_DRAFT',os.environ)
        with patch.dict(os.environ,{'LIGHTHEAD_MODE':'strict'},clear=True):
            setup_environment(False)
            self.assertNotIn('LIGHTHEAD_TP2_DEVICE_FALLBACK',os.environ)
        self.assertEqual(serving_default_base_bits('gemma4_text','torch.bfloat16'),7)
        self.assertEqual(serving_default_base_bits('gemma4_text','torch.bfloat16',speculative=True),5)
        self.assertEqual(serving_default_base_bits('qwen3_5','torch.float16'),5)
        self.assertGreater(serving_recovery_min_bytes(100,64,32,softcap=True),serving_recovery_min_bytes(100,64,32))

    def test_minimal_serving_registration(self):
        import torch  # preload outside sys.modules patch
        import sys
        from types import ModuleType,SimpleNamespace as NS
        from lighthead.integration import public_runtime as pr
        class Runner:
            def load_model(self):return 'loaded'
        vllm=ModuleType('vllm');vllm.__version__='0.34.0';vllm.envs=NS(VLLM_USE_FLASHINFER_SAMPLER=False)
        dist=ModuleType('vllm.distributed');dist.get_tensor_model_parallel_world_size=lambda:1;dist.get_pp_group=lambda:NS(world_size=1)
        mr=ModuleType('vllm.v1.worker.gpu.model_runner');mr.GPUModelRunner=Runner
        sampler=ModuleType('vllm.v1.worker.gpu.sample.sampler');sampler.Sampler=type('Sampler',(),{})
        Runner.model_config=NS(dtype=torch.float16)
        env=dict(USE_LIGHTHEAD='1',VLLM_USE_FLASHINFER_SAMPLER='1')
        with patch.dict(sys.modules,{'vllm':vllm,'vllm.distributed':dist,'vllm.v1.worker.gpu.model_runner':mr,'vllm.v1.worker.gpu.sample.sampler':sampler}),patch('lighthead.integration.runtime_compat.runner_api_issue',return_value=None),patch.dict(os.environ,env,clear=True),patch.object(pr,'_registered',False),patch.object(pr,'eligible_runner',return_value=(None,32)),patch.object(pr,'options',return_value={'public_startup':True,'variant':'progressive_int5','batch_sizes':[1]}) as opts,patch('lighthead.integration.bootstrap.plugin.install'),patch('lighthead.integration.vllm.live.install') as hook:
            pr.register();self.assertEqual(Runner().load_model(),'loaded');opts.assert_called_once_with(1,32);hook.assert_called_once_with({'public_startup':True,'variant':'progressive_int5','batch_sizes':[1],'speculative_runtime':False})
            self.assertNotIn('CUBLAS_WORKSPACE_CONFIG',os.environ);self.assertNotIn('VLLM_MARLIN_USE_ATOMIC_ADD',os.environ);self.assertEqual(os.environ['VLLM_USE_FLASHINFER_SAMPLER'],'1');self.assertNotIn('LIGHTHEAD_FORCE_PYTORCH_SAMPLER',os.environ)
            runner=Runner()
            runner.speculative_config=NS(num_speculative_tokens=3)
            resolve_widths=Mock(return_value={4:32,2:16})
            runner.vllm_config=NS(get_decode_cudagraph_query_lens=resolve_widths)
            pr._registered=False;opts.reset_mock();hook.reset_mock()
            pr.register();self.assertEqual(runner.load_model(),'loaded')
            resolve_widths.assert_called_once_with(4)
            opts.assert_called_once_with(1,decode_widths={1:32,2:16,4:32})
            hook.assert_called_once_with({'public_startup':True,'variant':'progressive_int5','batch_sizes':[1],'speculative_runtime':True})

    def test_runner_contract(self):
        import torch
        from types import SimpleNamespace as NS
        from lighthead.integration.public_runtime import eligible_runner
        cfg=dict(model_type='qwen3',tie_word_embeddings=False,vocab_size=4096,hidden_size=256)
        runner=NS(scheduler_config=NS(async_scheduling=False,max_num_seqs=32),cache_config=NS(enable_prefix_caching=False),model_config=NS(dtype=torch.float16,hf_config=NS(to_dict=lambda:cfg)))
        self.assertEqual(eligible_runner(runner),(None,32))
        runner.scheduler_config.async_scheduling=True;self.assertIsNotNone(eligible_runner(runner)[0]);runner.scheduler_config.async_scheduling=False
        runner.cache_config.enable_prefix_caching=True;self.assertIsNotNone(eligible_runner(runner)[0]);runner.scheduler_config.async_scheduling=True;self.assertEqual(eligible_runner(runner,verification=False),(None,32))
    def test_lazy_dispatch_tp1(self):
        import torch  # preload outside sys.modules patch
        import sys
        from types import ModuleType,SimpleNamespace as NS
        from lighthead.integration import public_runtime as pr
        class Runner:
            def load_model(self,*args,**kw):return 'loaded'
        vllm=ModuleType('vllm');vllm.__version__='0.34.0'
        dist=ModuleType('vllm.distributed');dist.get_tensor_model_parallel_world_size=lambda:1;dist.get_pp_group=lambda:NS(world_size=1)
        mr=ModuleType('vllm.v1.worker.gpu.model_runner');mr.GPUModelRunner=Runner
        sampler=ModuleType('vllm.v1.worker.gpu.sample.sampler');sampler.Sampler=type('Sampler',(),{})
        Runner.model_config=NS(dtype=torch.float16)
        env=dict(LIGHTHEAD_DEV_DIAGNOSTICS_DIR='/tmp/test-lighthead-dev',LIGHTHEAD_ACCEPT_RN_ASSUMPTIONS='1',VLLM_USE_FLASHINFER_SAMPLER='0',CUBLAS_WORKSPACE_CONFIG=':4096:8',VLLM_MARLIN_USE_ATOMIC_ADD='0')
        with patch.dict(sys.modules,{'vllm':vllm,'vllm.distributed':dist,'vllm.v1.worker.gpu.model_runner':mr,'vllm.v1.worker.gpu.sample.sampler':sampler}),patch('lighthead.integration.runtime_compat.runner_api_issue',return_value=None),patch.dict(os.environ,env,clear=True),patch.object(pr,'_registered',False),patch.object(pr,'eligible_runner',return_value=(None,4)),patch.object(pr,'options',return_value={'public_startup':True,'root':'/tmp/test-lighthead-dev','variant':'progressive_int5','batch_sizes':[1]}) as opts,patch('lighthead.integration.bootstrap.plugin.install') as base,patch('lighthead.integration.vllm.live.install') as hook:
            pr.register();hook.assert_not_called();self.assertEqual(Runner().load_model(),'loaded');opts.assert_called_once_with(1,4);base.assert_called_once();hook.assert_called_once_with({'public_startup':True,'root':'/tmp/test-lighthead-dev','variant':'progressive_int5','batch_sizes':[1],'speculative_runtime':False})
    def test_fatal_gpu_errors_not_swallowed(self):
        self.assertTrue(recoverable_native(RuntimeError('cached Lt descriptor mismatch')))
        self.assertFalse(recoverable_native(RuntimeError('CUDA error: illegal memory access')))
        self.assertFalse(recoverable_native(RuntimeError('CUDA out of memory')))
    def q(self):
        full=dict(descriptor='00',kernels=['kernel'],eager_bits_bad=0,graph_bits_bad=0,tested_values=1,workspace=0)
        records=[dict(m=1,compute_m=1,capacity=c,descriptor='00',qualified=True,kernel_match=True,kernels=['kernel'],eager_bits_bad=0,graph_bits_bad=0,conditional_bits_bad=0,tested_values=1,workspace=0) for c in (64,192)]
        return dict(backend='lt_transfer',m=1,stock_kernels=['kernel'],full_algo=full,records=records,native=[64,192])
    def test_native_cache_without_audit(self):
        with tempfile.TemporaryDirectory() as d,patch('lighthead.integration.native_qualify_worker.qualify_isolated') as discover,patch('lighthead.native.lt_backend.native.restore') as restore,patch('lighthead.native.lt_backend.native.qualify') as in_process:
            b=Mock();q=self.q();discover.return_value={1:q};restore.return_value=(b,['fresh'])
            args=(d,{'identity':'x'},None,None,1,[64,192],32,8,None,0,32,192)
            a=native_startup(*args);self.assertEqual(a[2],[64,192]);self.assertFalse(a[3]);discover.assert_called_once();restore.assert_called_once();self.assertTrue(restore.call_args.kwargs['verify_stock'])
            files=list(Path(d).glob('*.json'));self.assertEqual(len(files),1);self.assertNotIn('audit',json.loads(files[0].read_text()))
            cold_call=restore.call_args
            a=native_startup(*args);self.assertTrue(a[3]);self.assertEqual(a[4],['fresh']);discover.assert_called_once();self.assertEqual(restore.call_count,2);self.assertEqual(restore.call_args,cold_call)
            restore.side_effect=[RuntimeError('cached Lt descriptor rejected'),(b,['fresh'])];a=native_startup(*args);self.assertFalse(a[3]);self.assertEqual(discover.call_count,2);self.assertEqual(restore.call_count,4);in_process.assert_not_called()
    def test_prime_batches_misses_no_cache_commit_until_live_restore(self):
        with tempfile.TemporaryDirectory() as d,patch('lighthead.integration.native_qualify_worker.qualify_isolated') as discover,patch('lighthead.native.lt_backend.native.restore') as restore:
            q=self.q();b=Mock();discover.return_value={1:q,2:None};restore.return_value=(b,['fresh'])
            prepared=prime_native(d,{},None,None,{1:([64,192],192),2:([64,256],256)},32,8,0,32)
            self.assertEqual(discover.call_args.args[3],{1:[64,192],2:[64,256]});self.assertEqual(list(Path(d).glob('*.json')),[])
            result=native_startup(d,{},None,None,1,[64,192],32,8,None,0,32,192,prepared=prepared);self.assertFalse(result[3]);self.assertEqual(len(list(Path(d).glob('*.json'))),1)
            result=native_startup(d,{},None,None,2,[64,256],32,8,None,0,32,256,prepared=prepared);self.assertEqual(result[2],[]);discover.assert_called_once()
            self.assertEqual(prime_native(d,{},None,None,{1:([64,192],192)},32,8,0,32),{});discover.assert_called_once()
    def test_native_unqualified_fails_closed(self):
        with tempfile.TemporaryDirectory() as d,patch('lighthead.integration.native_qualify_worker.qualify_isolated',return_value={1:None}),patch('lighthead.native.lt_backend.native.restore') as restore:
            r=native_startup(d,{},None,None,1,[64,192],32,8,None,0,32,192);self.assertEqual(r[2],[]);self.assertEqual(list(Path(d).glob('*.json')),[]);restore.assert_not_called()
    def test_fresh_restore_failure_not_cached(self):
        with tempfile.TemporaryDirectory() as d,patch('lighthead.integration.native_qualify_worker.qualify_isolated',return_value={1:self.q()}),patch('lighthead.native.lt_backend.native.restore',side_effect=RuntimeError('stock eager/graph mismatch')):
            args=(d,{},None,None,1,[64,192],32,8,None,0,32,192)
            self.assertEqual(native_startup(*args)[2],[]);self.assertEqual(list(Path(d).glob('*.json')),[])
        with tempfile.TemporaryDirectory() as d,patch('lighthead.integration.native_qualify_worker.qualify_isolated',return_value={1:self.q()}),patch('lighthead.native.lt_backend.native.restore',side_effect=RuntimeError('CUDA error: illegal memory access')):
            with self.assertRaisesRegex(RuntimeError,'illegal memory'):native_startup(d,{},None,None,1,[64,192],32,8,None,0,32,192)
    def test_compare_length_and_missing_sequences(self):
        r=compare([[1,2],[3]],[[1],[3],[4]]);self.assertFalse(r['exact']);self.assertEqual(r['total_tokens'],4);self.assertEqual(r['matching_token_positions'],2);self.assertEqual(r['exact_sequences'],1);self.assertEqual(r['first_differences'][0]['first_diff'],1)
    def test_verify_stock_nondeterminism_and_speed(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);jobs=[]
            for mode,rep,ids in [('stock',1,[[1,2]]),('stock',2,[[1,3]]),('speed',1,[[1,2]])]:
                path=f'{mode}{rep}';r=root/path;r.mkdir();write(r/'tokens.json',ids);write(r/'config.json',dict(settings={'seed':1}));jobs.append(dict(c=1,mode=mode,repeat=rep,path=path))
            write(root/'manifest.json',dict(complete=True,jobs=jobs));self.assertFalse(verify_run(root));z=json.loads((root/'token_comparison.json').read_text());self.assertEqual(z['details'][-1]['status'],'STOCK_NONDETERMINISTIC')
            write(root/'stock2/tokens.json',[[1,2]]);self.assertTrue(verify_run(root))

if __name__=='__main__':unittest.main(verbosity=2)
