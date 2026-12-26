import contextlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from . import server_benchmark as b
from .qrita_serving import install_witness


def fake_qrita(logits,k,p):
    # Qrita fixture
    return logits


LOG="""Successful requests:                     128
Failed requests:                         0
Benchmark duration (s):                  13.75
Total input tokens:                      31140
Total generated tokens:                  21684
Output token throughput (tok/s):         1576.76
Mean TPOT (ms):                          16.67
"""


class ServerBenchmarkTests(unittest.TestCase):
    def args(self,d):
        p=Path(d)/'dataset.jsonl';p.write_text('{}\n')
        return b.parser().parse_args(['--model','example/model','--out',d+'/out',
            '--input-dataset',str(p),'--concurrency','1','32','--repeats','3','--num-prompts-c1','128'])

    def test_default_c1_request_count(self):
        args=b.parser().parse_args(["--model","example/model","--out","runs/test"])
        self.assertEqual(b.prompt_count(args,1),16)
        self.assertEqual(b.prompt_count(args,8),128)

    def test_short_c1_reuses_only_unchanged_stock(self):
        import csv
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d);a.vocab_size=100;a.repeats=1;a.skip_witness=True
            calls=[]
            @contextlib.contextmanager
            def server(arg,mode,log,*,witness_dir=None):
                Path(log).write_text('[LightHead] TP1 ready M=[1, 32]' if mode=='lighthead' else '')
                yield
            def client(arg,c,log,*,witness=False):
                n=b.prompt_count(arg,c)
                calls.append((Path(log).parent.name,c,n))
                return dict(output_tok_s=110. if 'lighthead' in str(log) else 100.,successful_requests=n,failed_requests=0)
            with patch.object(b,'server',server),patch.object(b,'run_client',client),patch.object(b,'capture_command',return_value='fake'),patch.object(b.shutil,'which',return_value='vllm'),patch.object(b,'checkpoint_metadata',return_value={'vocab_size':100}):
                old=b.run(a)
                a.out=Path(d)/'short';a.reuse_stock=old;a.num_prompts_c1=16
                calls.clear()
                new=b.run(a)
                self.assertEqual(calls,[('stock',1,16),('lighthead',1,16),('lighthead',32,128)])
                manifest=b.read(new/'manifest.json')
                self.assertEqual(manifest['stock_reused_concurrency'],[32])
                self.assertEqual(manifest['stock_repeats_by_c'],{'1':1,'32':1})
                with (new/'summary.csv').open() as f:rows=list(csv.DictReader(f))
                self.assertEqual([r['num_prompts'] for r in rows],['16','128'])
                # Reusing the mixed-source run requires identical C counts.
                a.out=Path(d)/'short_again';a.reuse_stock=new
                calls.clear();b.run(a)
                self.assertEqual(calls,[('lighthead',1,16),('lighthead',32,128)])
            for c,witness,n in [(1,False,16),(32,False,128),(1,True,1),(32,True,32)]:
                cmd=b.client_command(a,c,witness=witness)
                self.assertEqual(int(cmd[cmd.index('--num-prompts')+1]),n)
            a.num_prompts_c1=0
            with self.assertRaises(ValueError):b.validate(a)

    def test_qwen4_compat_template_and_preflight_error(self):
        from io import BytesIO
        from urllib.error import HTTPError
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d)
            model=Path(d)/"qwen4";model.mkdir()
            (model/"config.json").write_text(json.dumps(dict(model_type="qwen4_moe",vocab_size=100)))
            compat=model/"tokenizer-compat";compat.mkdir()
            template=compat/"chat_template.jinja";template.write_text("{{ messages }}")
            a.model=str(model)
            md=b.checkpoint_metadata(a)
            self.assertEqual(a.chat_template,str(template))
            self.assertEqual(md["chat_template_sha256"],b.sha(template))
            cmd=b.server_command(a)
            self.assertEqual(cmd[cmd.index("--chat-template")+1],str(template))
            self.assertNotIn("--trust-remote-code",cmd)
            error=HTTPError("http://localhost",400,"Bad Request",{},BytesIO(b'{"error":"template unavailable"}'))
            log=Path(d)/"chat_preflight.log"
            with patch.object(b,"urlopen",side_effect=error) as call:
                with self.assertRaisesRegex(b.ChatPreflightError,"template unavailable"):
                    b.chat_preflight(a,log)
                payload=json.loads(call.call_args.args[0].data)
                self.assertEqual(payload["top_k"],a.top_k)
                self.assertFalse(payload["chat_template_kwargs"]["enable_thinking"])
            self.assertIn("HTTP 400",log.read_text())
            self.assertIn("template unavailable",log.read_text())

    def test_mtp_config_native_draft_and_target_only_shadow(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d);a.mtp=True;a.mtp_index_share=True;a.num_speculative_tokens=2
            a.spec_shadow=True
            b.validate(a)
            cmd=b.server_command(a)
            spec=json.loads(cmd[cmd.index('--speculative-config')+1])
            self.assertEqual(spec,dict(method='mtp',num_speculative_tokens=2,draft_sample_method='greedy',
                rejection_sample_method='standard',enable_adaptive_verification=False,index_share_for_mtp_iteration=True))
            self.assertEqual(b.server_env(a,'lighthead',base={})['LIGHTHEAD_SPEC_DRAFT'],'0')
            self.assertEqual(b.server_env(a,'lighthead',base={})['LIGHTHEAD_EXPERIMENTAL_MTP_TARGET'],'1')
            self.assertNotIn('LIGHTHEAD_EXPERIMENTAL_MTP_TARGET',b.server_env(a,'stock',base={}))
            @contextlib.contextmanager
            def fake_server(arg,mode,log,*,witness_dir=None):
                Path(log).write_text('[LightHead] TP1 speculative target_sampling ready M=[128]\n'
                    '[LightHead] TP1 speculative target_sampling replay M=128\n'
                    '[LightHead] speculative target_sampling shadow checked=8 mismatch=0 rows=256 distribution=True tokens=True consensus=True draft_rows=128 draft_steps=8\n')
                yield
            with patch.object(b,'server',fake_server),patch.object(b,'run_client'),patch.object(b,'capture_command',return_value='fake'),patch.object(b.shutil,'which',return_value='vllm'),patch.object(b,'checkpoint_metadata',return_value={'vocab_size':100}):
                out=b.run(a)
            audit=b.read(out/'shadow_accuracy.json')
            self.assertTrue(audit['passed'])
            self.assertEqual(audit['draft_scope'],'native_unchanged')
            self.assertEqual(audit['verified_draft_rows'],128)
            self.assertFalse(audit['speculative_evidence']['draft_replay'])
            a.tp=2;a.devices='0,1'
            self.assertTrue(b.device_requested(a,speculative=True))
            self.assertFalse(b.tp2_draft_requested(a))
            a.tp2_spec_draft=True
            with self.assertRaises(ValueError):b.validate(a)

    def test_tp2_dynamic_serving_diagnostics(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d);a.tp=2;a.devices='0,1';a.tp2_device_fallback=False
            calls=[]
            @contextlib.contextmanager
            def fake_server(arg,mode,log,*,witness_dir=None):
                calls.append(mode)
                env=b.server_env(arg,mode,base={'LIGHTHEAD_DEV_DIAGNOSTICS_DIR':'bad'})
                self.assertNotIn('LIGHTHEAD_DEV_DIAGNOSTICS_DIR',env)
                self.assertEqual(env['LIGHTHEAD_TP2_QUERY_MODE'],'direct_fused_global')
                if arg.tp2_serving_profile:
                    self.assertEqual(env['LIGHTHEAD_TP2_SERVING_PROFILE'],'1')
                    Path(log).write_text('[LightHead] TP2 serving timing M=32 route=fast samples=64 graph_gpu=1000\n')
                else:
                    self.assertEqual(env['LIGHTHEAD_TP2_SERVING_SHADOW'],'1')
                    Path(log).write_text('[LightHead] TP2 serving shadow checked=1024 mismatch=0 ref_rank_bad=0 actual_rank_bad=0\n')
                yield
            with patch.object(b,'server',fake_server),patch.object(b,'run_client'),patch.object(b,'capture_command',return_value='fake'),patch.object(b.shutil,'which',return_value='vllm'),patch.object(b,'checkpoint_metadata',return_value={'vocab_size':100}):
                a.tp2_serving_profile=True
                root=b.run(a)
                self.assertIn('graph_gpu=1000',(root/'profile.log').read_text())
                self.assertFalse((root/'summary.csv').exists())
                a.tp2_serving_profile=False;a.tp2_serving_shadow=True;a.out=Path(d)/'shadow'
                root=b.run(a)
                self.assertEqual(b.read(root/'shadow_accuracy.json')['checked_rows'],1024)
                self.assertTrue(b.read(root/'shadow_accuracy.json')['passed'])
                self.assertFalse((root/'summary.csv').exists())
            self.assertEqual(calls,['lighthead','lighthead'])
            a.tp2_query_mode='direct_fused'
            self.assertEqual(b.server_env(a,'lighthead',base={})['LIGHTHEAD_TP2_QUERY_MODE'],'direct_fused')
            a.tp2_serving_profile=True
            with self.assertRaises(ValueError):b.validate(a)

    def test_spec_device_flag_and_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d);a.tp2_spec_device_fallback=True
            with self.assertRaises(ValueError):b.validate(a)
            a.tp=2;a.devices='0,1';a.draft_model='example/draft'
            b.validate(a)
            self.assertEqual(b.server_env(a,'lighthead',base={})['LIGHTHEAD_TP2_SPEC_DEVICE_FALLBACK'],'1')
            self.assertEqual(b.server_env(a,'lighthead',base={})['LIGHTHEAD_TP2_SPEC_GLOBAL_CUTOFF'],'1')
            a.tp2_spec_global_cutoff=False
            self.assertEqual(b.server_env(a,'lighthead',base={})['LIGHTHEAD_TP2_SPEC_GLOBAL_CUTOFF'],'0')
            a.tp2_spec_global_cutoff=True
            self.assertNotIn('LIGHTHEAD_TP2_SPEC_DEVICE_FALLBACK',b.server_env(a,'stock',base={}))
            a.tp2_spec_device_profile=True
            with self.assertRaises(ValueError):b.validate(a)
            a.spec_shadow=True;b.validate(a)
            self.assertEqual(b.server_env(a,'lighthead',base={})['LIGHTHEAD_TP2_SPEC_DEVICE_PROFILE'],'1')
            self.assertNotIn('LIGHTHEAD_TP2_SPEC_DEVICE_PROFILE',b.server_env(a,'stock',base={}))
            a.spec_timing=True;a.spec_shadow=True
            with self.assertRaises(ValueError):b.validate(a)
        log="""[LightHead] TP2 spec device fallback rank=0 ready M=[1, 2, 32] extra_allocated_bytes=42
[LightHead] TP2 spec device fallback rank=1 ready M=[2, 32] extra_allocated_bytes=43
[LightHead] TP2 spec device fallback replay M=32 Q=32; no CPU decision readback steps=128/130 rows=4000/4100
[LightHead] TP2 spec device stats steps=127 rows=3900 compact=3800 sampler_rescue=30 native_packet=40 full_head=30
[LightHead] TP2 spec device shadow steps=65 rows=2000 forced_full=2 forced_packet=1
"""
        ev=b.spec_device_evidence(log)
        self.assertEqual(ev['ready_shapes'],[2,32])
        self.assertTrue(ev['replay'])
        self.assertEqual(ev['sampled_gpu_counters']['rows'],3900)
        self.assertEqual(ev['shadow_forced_packet'],1)

    def test_fusion_ablation_and_tp1_profile_env(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d)
            a.fused_restore=True
            a.spec_sparse_union=True
            a.draft_model='example/draft'
            a.spec_timing=True
            b.validate(a)
            lh=b.server_env(a,'lighthead',base={})
            stock=b.server_env(a,'stock',base={'LIGHTHEAD_FUSED_RESTORE':'1','LIGHTHEAD_SPEC_SPARSE_UNION':'1','LIGHTHEAD_SPEC_TIMING':'1'})
            self.assertEqual(lh['LIGHTHEAD_FUSED_RESTORE'],'1')
            self.assertEqual(lh['LIGHTHEAD_SPEC_SPARSE_UNION'],'1')
            self.assertEqual(lh['LIGHTHEAD_SPEC_TIMING'],'1')
            self.assertNotIn('LIGHTHEAD_FUSED_RESTORE',stock)
            self.assertNotIn('LIGHTHEAD_SPEC_SPARSE_UNION',stock)
            self.assertNotIn('LIGHTHEAD_SPEC_TIMING',stock)
            a.spec_sparse_union=False
            self.assertEqual(b.server_env(a,'lighthead',base={})['LIGHTHEAD_SPEC_SPARSE_UNION'],'0')
            a.spec_sparse_union=True

            a.spec_shadow=True
            with self.assertRaises(ValueError):b.validate(a)
            a.tp=2;a.devices='0,1'
            b.validate(a)
            lh=b.server_env(a,'lighthead',base={})
            self.assertEqual(lh['LIGHTHEAD_TP2_SPEC_TIMING'],'1')
            self.assertNotIn('LIGHTHEAD_SPEC_TIMING',lh)

    def test_tp1_tiled_seed_env(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d)
            a.spec_tiled_seed=True
            with self.assertRaises(ValueError):b.validate(a)
            a.draft_model='example/draft'
            b.validate(a)
            lh=b.server_env(a,'lighthead',base={})
            self.assertEqual(lh['LIGHTHEAD_SPEC_TILED_SEED'],'1')
            self.assertNotIn('LIGHTHEAD_SPEC_TILED_SEED',b.server_env(a,'stock',base=lh))
            a.spec_tiled_seed=False
            self.assertNotIn('LIGHTHEAD_SPEC_TILED_SEED',b.server_env(a,'lighthead',base=lh))

    def test_tp1_tile_max_seed_env(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d)
            a.spec_tile_max_seed=True
            with self.assertRaises(ValueError):b.validate(a)
            a.draft_model='example/draft'
            b.validate(a)
            lh=b.server_env(a,'lighthead',base={})
            self.assertEqual(lh['LIGHTHEAD_SPEC_TILE_MAX_SEED'],'1')
            self.assertEqual(lh['LIGHTHEAD_SPEC_TILE_MAX_PER_TILE'],'1')
            a.spec_tile_max_per_tile=4
            b.validate(a)
            self.assertEqual(b.server_env(a,'lighthead',base={})['LIGHTHEAD_SPEC_TILE_MAX_PER_TILE'],'4')
            a.spec_tile_max_per_tile=1
            a.spec_seed_quality=True
            with self.assertRaises(ValueError):b.validate(a)
            a.spec_timing=True
            b.validate(a)
            self.assertEqual(b.server_env(a,'lighthead',base={})['LIGHTHEAD_SPEC_SEED_QUALITY'],'1')
            a.spec_seed_quality=False
            a.spec_uncertain_candidates=True
            b.validate(a)
            self.assertEqual(b.server_env(a,'lighthead',base={})['LIGHTHEAD_SPEC_UNCERTAIN_CANDIDATES'],'1')
            a.spec_timing=False
            with self.assertRaises(ValueError):b.validate(a)
            a.spec_uncertain_candidates=False
            a.spec_prune_native_union=True
            b.validate(a)
            lh=b.server_env(a,'lighthead',base={})
            self.assertEqual(lh['LIGHTHEAD_SPEC_PRUNE_NATIVE_UNION'],'1')
            self.assertNotIn('LIGHTHEAD_SPEC_PRUNE_NATIVE_UNION',b.server_env(a,'stock',base=lh))
            a.spec_prune_native_union=False
            self.assertNotIn('LIGHTHEAD_SPEC_TILE_MAX_SEED',b.server_env(a,'stock',base=lh))
            a.spec_tiled_seed=True
            with self.assertRaises(ValueError):b.validate(a)
            a.spec_tiled_seed=False
            a.spec_tile_max_seed=False
            self.assertNotIn('LIGHTHEAD_SPEC_TILE_MAX_SEED',b.server_env(a,'lighthead',base=lh))

    def test_tp1_multi_dense_rescue_env(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d)
            a.spec_multi_dense_rescue=True
            with self.assertRaises(ValueError):b.validate(a)
            a.draft_model='example/draft'
            b.validate(a)
            lh=b.server_env(a,'lighthead',base={})
            self.assertEqual(lh['LIGHTHEAD_SPEC_MULTI_DENSE_RESCUE'],'1')
            self.assertNotIn('LIGHTHEAD_SPEC_MULTI_DENSE_RESCUE',b.server_env(a,'stock',base=lh))
            a.spec_multi_dense_rescue=False
            self.assertNotIn('LIGHTHEAD_SPEC_MULTI_DENSE_RESCUE',b.server_env(a,'lighthead',base=lh))

    def test_tp1_candidate_overlap_diagnostic(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d)
            a.draft_model='example/draft';a.spec_candidate_overlap=True
            with self.assertRaises(ValueError):b.validate(a)
            a.spec_timing=True;a.spec_timing_every=16
            b.validate(a)
            lh=b.server_env(a,'lighthead',base={})
            self.assertEqual(lh['LIGHTHEAD_SPEC_CANDIDATE_OVERLAP'],'1')
            self.assertEqual(lh['LIGHTHEAD_SPEC_TIMING_EVERY'],'16')
            self.assertNotIn('LIGHTHEAD_SPEC_CANDIDATE_OVERLAP',b.server_env(a,'stock',base=lh))
            @contextlib.contextmanager
            def fake_server(arg,mode,log,*,witness_dir=None):
                self.assertEqual(mode,'lighthead')
                Path(log).write_text('[LightHead] spec timing target Q=128 samples=8 mean_M=121.0 mismatches=0 refine_us=350.0\n'
                    '[LightHead] spec candidate overlap Q=128 stage=initial samples=8 ideal_reuse_pct=25.00 adjacent_jaccard_pct=33.33 groups=2 rows=4 occurrences=8 unique=6 adjacent_pairs=2 adjacent_intersection=2 adjacent_union=6 all_common=2 excluded_groups=0\n')
                yield
            with patch.object(b,'server',fake_server),patch.object(b,'run_client'),patch.object(b,'capture_command',return_value='fake'),patch.object(b.shutil,'which',return_value='vllm'),patch.object(b,'checkpoint_metadata',return_value={'vocab_size':100}):
                root=b.run(a)
                self.assertTrue(b.read(root/'manifest.json')['candidate_overlap_observed'])
                self.assertEqual(b.read(root/'candidate_overlap.json')['overlap'][0]['ideal_reuse_pct'],25.)
                self.assertIn('350.00',(root/'profile_summary.md').read_text())
                self.assertFalse((root/'summary.csv').exists())

    def test_tp1_radix_cutoff_is_opt_in_and_stock_is_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d);a.tp1_radix_cutoff=True
            b.validate(a)
            key='LIGHTHEAD_EXPERIMENTAL_TP1_RADIX_CUTOFF'
            self.assertEqual(b.server_env(a,'lighthead',base={})[key],'1')
            self.assertNotIn(key,b.server_env(a,'stock',base={key:'1'}))
            a.draft_model='example/draft'
            with self.assertRaisesRegex(ValueError,'ordinary 16-bit TP1'):b.validate(a)

    def test_spec_dense_topk_opt_in_and_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d)
            a.tp=2;a.devices='0,1';a.draft_model='example/draft'
            a.tp2_dense_topk_triton=True
            b.validate(a)
            key='LIGHTHEAD_EXPERIMENTAL_TP2_DENSE_TOPK_TRITON'
            self.assertEqual(b.server_env(a,'lighthead',base={})[key],'1')
            self.assertNotIn(key,b.server_env(a,'stock',base={key:'1'}))
            log="TP2 Triton dense Top-k rank=0 qualified N=123 K=65"
            self.assertEqual(b.dense_topk_ranks(log,spec=True),set())
            log+="\nTP2 spec Triton dense Top-k rank=0 ready M=[64]\nTP2 spec Triton dense Top-k rank=1 ready M=[64]"
            self.assertEqual(b.dense_topk_ranks(log,spec=True),{0,1})
            a.top_k=128
            with self.assertRaisesRegex(ValueError,r'W\+1'):b.validate(a)

    def test_env_isolation_and_equal_commands(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d)
            base={'LIGHTHEAD_INITIAL_TOKEN_EARLY_EXIT':'1','LIGHTHEAD_DEV_DIAGNOSTICS_DIR':'bad',
                  'LIGHTHEAD_CACHE_DIR':'cache','HF_HOME':'hf','VLLM_PLUGINS':'other'}
            stock=b.server_env(a,'stock',base=base)
            lh=b.server_env(a,'lighthead',base=base)
            witness=b.server_env(a,'stock',Path(d),base=base)
            for env in (stock,lh,witness):
                self.assertEqual(env['VLLM_USE_FLASHINFER_SAMPLER'],'0')
                self.assertEqual(env['LIGHTHEAD_CACHE_DIR'],'cache')
                self.assertNotIn('LIGHTHEAD_DEV_DIAGNOSTICS_DIR',env)
                self.assertNotIn('LIGHTHEAD_INITIAL_TOKEN_EARLY_EXIT',env)
            self.assertEqual(stock['USE_LIGHTHEAD'],'0')
            self.assertEqual(lh['USE_LIGHTHEAD'],'1')
            self.assertTrue(a.spec_sparse_union)
            self.assertNotIn('LIGHTHEAD_SPEC_SPARSE_UNION',lh)

            self.assertEqual(witness['VLLM_PLUGINS'],'lighthead')
            self.assertNotIn('LIGHTHEAD_QRITA_WITNESS_DIR',stock)
            self.assertNotIn('LIGHTHEAD_QRITA_WITNESS_DIR',lh)
            sc=b.server_command(a)
            self.assertEqual(sc[sc.index('--max-num-seqs')+1],'32')
            self.assertIn('--async-scheduling',sc)
            graphs=json.loads(sc[sc.index('--compilation-config')+1])
            self.assertEqual(graphs['cudagraph_mode'],'FULL_AND_PIECEWISE')
            self.assertIn(32,graphs['decode_cudagraph_capture_request_sizes'])
            a.tp=2;a.devices='0,1'
            self.assertEqual(b.server_env(a,'lighthead',base={})['LIGHTHEAD_TP2_QUERY_MODE'],'direct_fused_global')
            cc=b.client_command(a,32)
            self.assertEqual(cc[cc.index('--num-prompts')+1],'128')

    def test_device_fallback_opt_in_and_replay_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d)
            self.assertIsNone(a.tp2_device_fallback)
            self.assertFalse(b.device_requested(a))
            a.tp2_device_fallback=True
            with self.assertRaisesRegex(ValueError,"ordinary FP16/BF16 TP2"):b.validate(a)
            a.tp=2;a.devices='0,1'
            for dtype in ('half','bfloat16'):
                a.dtype=dtype
                b.validate(a)
                self.assertEqual(b.server_env(a,'lighthead',base={})['LIGHTHEAD_TP2_DEVICE_FALLBACK'],'1')
            a.dtype='auto'
            with self.assertRaisesRegex(ValueError,"ordinary FP16/BF16 TP2"):b.validate(a)
            a.dtype='half'
            b.validate(a)
            self.assertEqual(b.server_env(a,'lighthead',base={})['LIGHTHEAD_TP2_DEVICE_FALLBACK'],'1')
            self.assertNotIn('LIGHTHEAD_TP2_DEVICE_FALLBACK',b.server_env(a,'stock',base={'LIGHTHEAD_TP2_DEVICE_FALLBACK':'1'}))
            a.tp2_serving_profile=True
            with self.assertRaisesRegex(ValueError,"ordinary FP16/BF16 TP2"):b.validate(a)
            log="""[LightHead] TP2 device fallback rank=0 ready M=[1, 8, 32] extra_allocated_bytes=100
[LightHead] TP2 device fallback rank=1 ready M=[1, 8, 32] extra_allocated_bytes=200
[LightHead] TP2 device fallback replay M=32 Q=32; no CPU decision readback steps=1/2 rows=32/64
[LightHead] TP2 device fallback replay M=8 Q=8; no CPU decision readback steps=128/130 rows=2048/2080
[LightHead] TP2 device shadow steps=128 rows=2048 fallback_steps=3 fallback_rows=32 forced_steps=2
"""
            e=b.device_fallback_evidence(log)
            self.assertEqual(e['ready_shapes'],[1,8,32])
            self.assertEqual(e['replayed_steps'],128)
            self.assertEqual(e['total_steps'],130)
            self.assertEqual(e['shadow_fallback_rows'],32)
            self.assertEqual(e['shadow_forced_steps'],2)
            self.assertFalse(b.device_fallback_evidence(log.splitlines()[0])['replay'])

    def test_default_device_routes_and_explicit_ablation(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d);a.tp=2;a.devices='0,1'
            for dtype in ('half','bfloat16'):
                a.dtype=dtype
                self.assertTrue(b.device_requested(a))
                self.assertEqual(b.server_env(a,'lighthead',base={})['LIGHTHEAD_TP2_DEVICE_FALLBACK'],'1')
            a.tp2_device_fallback=False
            self.assertEqual(b.server_env(a,'lighthead',base={})['LIGHTHEAD_TP2_DEVICE_FALLBACK'],'0')
            a.tp2_device_fallback=None
            a.tp2_serving_profile=True
            self.assertFalse(b.device_requested(a))
            a.tp2_serving_profile=False
            a.draft_model='example/draft';a.dtype='half'
            self.assertTrue(b.device_requested(a,speculative=True))
            self.assertEqual(b.server_env(a,'lighthead',base={})['LIGHTHEAD_TP2_SPEC_DEVICE_FALLBACK'],'1')
            a.tp2_spec_device_fallback=False
            self.assertEqual(b.server_env(a,'lighthead',base={})['LIGHTHEAD_TP2_SPEC_DEVICE_FALLBACK'],'0')
            a.tp2_spec_device_fallback=None
            a.dtype='bfloat16'
            self.assertFalse(b.device_requested(a,speculative=True))

    def test_scheduler_and_readback_ablations(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d);a.tp=2;a.devices='0,1'
            self.assertIn('--async-scheduling',b.server_command(a))
            a.async_scheduling=False
            self.assertIn('--no-async-scheduling',b.server_command(a))
            self.assertNotIn('--async-scheduling',b.server_command(a))
            a.tp2_decision_readback='pinned_event'
            b.validate(a)
            self.assertEqual(b.server_env(a,'lighthead',base={})['LIGHTHEAD_TP2_DECISION_READBACK'],'pinned_event')
            self.assertEqual(b.server_env(a,'lighthead',base={})['LIGHTHEAD_TP2_TOKEN_REPAIR'],'1')
            a.tp2_token_repair=False
            self.assertEqual(b.server_env(a,'lighthead',base={})['LIGHTHEAD_TP2_TOKEN_REPAIR'],'0')
            self.assertNotIn('LIGHTHEAD_TP2_TOKEN_REPAIR',b.server_env(a,'stock',base={}))
            self.assertNotIn('LIGHTHEAD_TP2_DECISION_READBACK',b.server_env(a,'stock',base={'LIGHTHEAD_TP2_DECISION_READBACK':'pinned_event'}))
            a.tp=1;a.devices='0'
            with self.assertRaisesRegex(ValueError,'ordinary TP2'):b.validate(a)
            a.tp2_decision_readback='blocking'
            a.draft_model='example/draft';a.async_scheduling=None
            self.assertNotIn('--async-scheduling',b.server_command(a))
            self.assertNotIn('--no-async-scheduling',b.server_command(a))

    def test_speculative_commands_and_stochastic_target(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d)
            a.draft_model='example/draft';a.concurrency=[1,8,16,32]
            b.validate(a)
            sc=b.server_command(a)
            spec=json.loads(sc[sc.index('--speculative-config')+1])
            self.assertEqual(spec,dict(method='eagle3',model='example/draft',
                num_speculative_tokens=3,draft_sample_method='greedy',rejection_sample_method='standard'))
            self.assertEqual(json.loads(sc[sc.index('--compilation-config')+1])['cudagraph_mode'],'PIECEWISE')
            lh=b.server_env(a,'lighthead',base={})
            self.assertEqual(lh['LIGHTHEAD_MAX_M'],'128')
            self.assertEqual(lh['LIGHTHEAD_SPEC_DRAFT'],'1')
            self.assertEqual(lh['LIGHTHEAD_SPEC_TARGET_SAMPLING'],'stochastic')
            self.assertNotIn('LIGHTHEAD_SPEC_DRAFT',b.server_env(a,'stock',base={}))
            cc=b.client_command(a,32)
            self.assertEqual(cc[cc.index('--temperature')+1],'0.6')
            self.assertEqual(cc[cc.index('--top-k')+1],'20')
            a.tp=2;a.devices='0,1'
            b.validate(a)
            lh=b.server_env(a,'lighthead',base={})
            self.assertNotIn('LIGHTHEAD_TP2_QUERY_MODE',lh)
            self.assertEqual(lh['LIGHTHEAD_SPEC_DRAFT'],'1')
            self.assertEqual(lh['LIGHTHEAD_TP2_SPEC_DRAFT_MODE'],'native')
            self.assertEqual(lh['LIGHTHEAD_SPEC_TARGET_SAMPLING'],'stochastic')
            a.tp2_spec_draft=False
            b.validate(a)
            lh=b.server_env(a,'lighthead',base={})
            self.assertEqual(lh['LIGHTHEAD_SPEC_DRAFT'],'0')
            self.assertNotIn('LIGHTHEAD_TP2_SPEC_DRAFT_MODE',lh)
            a.tp2_spec_draft=None
            a.dtype='bfloat16'
            self.assertEqual(b.server_env(a,'lighthead',base={})['LIGHTHEAD_SPEC_DRAFT'],'0')
            a.dtype='half'
            a.tp2_spec_draft=True
            a.tp2_spec_draft_mode='certified'
            b.validate(a)
            lh=b.server_env(a,'lighthead',base={})
            self.assertEqual(lh['LIGHTHEAD_SPEC_DRAFT'],'1')
            self.assertEqual(lh['LIGHTHEAD_TP2_SPEC_DRAFT_MODE'],'certified')
            self.assertEqual(lh['LIGHTHEAD_SPEC_TARGET_SAMPLING'],'stochastic')
            self.assertNotIn('LIGHTHEAD_TP2_SPEC_DRAFT_MODE',b.server_env(a,'stock',base={}))
            a.tp2_spec_draft_mode='native'
            self.assertEqual(b.server_env(a,'lighthead',base={})['LIGHTHEAD_TP2_SPEC_DRAFT_MODE'],'native')
            a.base_bits=7
            with self.assertRaisesRegex(ValueError,'INT5'):b.validate(a)

    def test_speculative_evidence(self):
        log="""[LightHead] TP1 speculative target_sampling ready M=[16, 32, 64, 128]
[LightHead] TP1 speculative draft ready M=[1, 8, 16, 32]
[LightHead] TP1 speculative draft replay M=32
[LightHead] TP1 speculative target_sampling replay M=128"""
        e=b.speculative_evidence(log,1)
        self.assertEqual(e['status'],'target_and_draft_replay')
        self.assertEqual(e['target_shapes'],[16,32,64,128])
        self.assertEqual(e['draft_shapes'],[1,8,16,32])
        self.assertEqual(b.speculative_evidence(log.split('\n[LightHead] TP1 speculative draft replay')[0],1)['status'],'no_spec_replay_observed')
        self.assertEqual(b.speculative_evidence('',2)['status'],'no_spec_replay_observed')
        log2=('[LightHead] TP2 speculative target_sampling rank=0 ready M=[16, 32, 64, 128]\n'
              '[LightHead] TP2 speculative target_sampling rank=1 ready M=[16, 32, 64, 128]\n'
              '[LightHead] TP2 speculative target_sampling accelerated M=128; rows=128/128')
        self.assertEqual(b.speculative_evidence(log2,2)['status'],'target_replay_only')
        self.assertEqual(b.speculative_evidence(log2,2)['target_shapes'],[16,32,64,128])
        log2+='\n[LightHead] TP2 speculative draft rank=0 ready M=[1, 8, 32]\n[LightHead] TP2 speculative draft rank=1 ready M=[1, 8, 32]'
        log2+='\n[LightHead] TP2 speculative draft replay M=32 Q=32 mode=certified rank=0\n[LightHead] TP2 speculative draft replay M=32 Q=32 mode=certified rank=1'
        e=b.speculative_evidence(log2,2)
        self.assertEqual(e['status'],'target_and_draft_replay')
        self.assertEqual(e['draft_shapes'],[1,8,32])
        self.assertEqual(e['draft_certified_replay_shapes'],[32])

    def test_parse_and_missing_failures(self):
        self.assertEqual(b.parse_log(LOG,128)['output_tok_s'],1576.76)
        for bad in [LOG.replace('128','127'),LOG.replace('0\nBenchmark','1\nBenchmark'),LOG.replace('Output token throughput','Other')]:
            with self.assertRaises(ValueError):b.parse_log(bad,128)

    def test_witness_flat_and_module_binding(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            nested=NS(apply_top_k_top_p_triton=fake_qrita)
            ns={'topk_topp_triton':nested}
            exec('def apply_top_k_top_p(logits,k,p):return topk_topp_triton.apply_top_k_top_p_triton(logits,k,p)',ns)
            ops=NS(HAS_TRITON=True,apply_top_k_top_p=ns['apply_top_k_top_p'],
                   topk_topp_triton=nested,apply_top_k_top_p_triton=fake_qrita)
            torch=NS(float32='f32',cuda=NS(is_current_stream_capturing=lambda:False))
            install_witness(ops,torch,root)
            (root/'phase.txt').write_text('probe_c32')
            logits=NS(is_cuda=True,dtype='f32',shape=(31,100))
            self.assertIs(ops.apply_top_k_top_p(logits,20,.95),logits)
            self.assertIs(ops.apply_top_k_top_p_triton,fake_qrita)
            e=b.witness_evidence(root,100,[1,32])
            self.assertEqual(e['sampler'],'qrita')
            self.assertTrue(e['per_c_witness']['32'])
            self.assertFalse(e['per_c_witness']['1'])
            self.assertEqual(b.witness_evidence(root,99,[32])['sampler'],'stock_unverified')
            worker=root/f'worker_{os.getpid()}.json'
            z=b.read(worker);z['qrita_source_marker']=False;b.write(worker,z)
            self.assertEqual(b.witness_evidence(root,100,[32])['sampler'],'native_triton_top_k_top_p')
        with tempfile.TemporaryDirectory() as d:
            flat=NS(HAS_TRITON=True,apply_top_k_top_p_triton=fake_qrita)
            install_witness(flat,torch,d)
            flat.apply_top_k_top_p_triton(logits,20,.95)
            self.assertTrue(b.witness_evidence(d,100,[32])['full_vocab_dispatch_confirmed'])

    def test_distinct_ready_ranks(self):
        row='[LightHead] TP2 rank=0 ready M=[1, 32]'
        other='[LightHead] TP2 rank=1 ready M=[1, 64]'
        self.assertEqual(b.ready_shapes(row+'\n'+row,2),[])
        self.assertEqual(b.ready_shapes(row+'\n'+other,2),[1])

    def test_controller_witness_then_clean_timed_arms(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d);a.vocab_size=100
            calls=[]
            @contextlib.contextmanager
            def server(arg,mode,log,*,witness_dir=None):
                calls.append((mode,witness_dir is not None))
                Path(log).write_text('[LightHead] TP1 ready M=[1, 32]' if mode=='lighthead' else '')
                if witness_dir:
                    b.write(witness_dir/'worker_1.json',dict(qrita_source_marker=True,
                        dispatches=[dict(phase='startup',shape=[1,100],captured=True),
                                    dict(phase='startup',shape=[32,100],captured=True)]))
                yield
            def client(arg,c,log,*,witness=False):
                return dict(output_tok_s=110. if 'lighthead' in str(log) else 100.,
                            successful_requests=c if witness else 128,failed_requests=0)
            with patch.object(b,'server',server),patch.object(b,'run_client',client),patch.object(b,'capture_command',return_value='fake'),patch.object(b.shutil,'which',return_value='vllm'),patch.object(b,'checkpoint_metadata',return_value={'vocab_size':100}):
                root=b.run(a)
            self.assertEqual(calls,[('stock',True),('stock',False),('lighthead',False)])
            manifest=b.read(root/'manifest.json')
            self.assertTrue(manifest['complete'])
            self.assertFalse(manifest['timed_witness'])
            self.assertEqual(manifest['stock_sampler'],'qrita')
            import csv
            with (root/'summary.csv').open() as f:rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),2)
            self.assertAlmostEqual(float(rows[0]['gain_pct']),10.)
            self.assertEqual(rows[0]['model'],'example/model')
            self.assertEqual(rows[0]['stock_repeats'],'3')
            self.assertEqual(rows[0]['lighthead_repeats'],'3')

            # The existing Stock arm and its evidence survive a bit-width
            # change without any Stock (including the witness) process.
            a.reuse_stock=root
            a.out=Path(d)/'int7'
            a.base_bits=7
            calls.clear()
            with patch.object(b,'server',server),patch.object(b,'run_client',client),patch.object(b,'capture_command',return_value='fake'),patch.object(b.shutil,'which',return_value='vllm'),patch.object(b,'checkpoint_metadata',return_value={'vocab_size':100}):
                new=b.run(a)
                a.out=Path(d)/'mismatch'
                a.temperature=.7
                with self.assertRaisesRegex(ValueError,'temperature'):
                    b.run(a)
                self.assertFalse(a.out.exists())
            self.assertEqual(calls,[('lighthead',False)])
            self.assertFalse((new/'stock').exists())
            self.assertFalse((new/'witness').exists())
            self.assertEqual(b.read(new/'manifest.json')['stock_reused_from'],str(root))
            self.assertEqual(b.read(new/'qrita_evidence.json'),b.read(root/'qrita_evidence.json'))
            self.assertEqual((new/'summary.csv').read_text(),(root/'summary.csv').read_text())

            # Standalone Stock measures no LightHead, retains witness and reusable data.
            a.reuse_stock=None
            a.out=Path(d)/'stock-only'
            a.temperature=.6
            a.stock_only=True
            calls.clear()
            with patch.object(b,'server',server),patch.object(b,'run_client',client),patch.object(b,'capture_command',return_value='fake'),patch.object(b.shutil,'which',return_value='vllm'),patch.object(b,'checkpoint_metadata',return_value={'vocab_size':100}):
                stock=b.run(a)
                self.assertEqual(calls,[('stock',True),('stock',False)])
                with (stock/'summary.csv').open() as f:
                    partial=list(csv.DictReader(f))
                self.assertEqual(len(partial),2)
                self.assertEqual(partial[0]['lighthead_tok_s'],'')
                self.assertEqual(partial[0]['acceleration_status'],'stock_only')
                a.stock_only=False
                a.reuse_stock=stock
                a.out=Path(d)/'stock-only-paired'
                calls.clear()
                b.run(a)
                self.assertEqual(calls,[('lighthead',False)])

            # Spec target and draft logs are distinct from ordinary ready logs.
            a.reuse_stock=None
            a.out=Path(d)/'spec'
            a.temperature=.6
            a.draft_model='example/draft'
            a.base_bits=5
            calls.clear()
            @contextlib.contextmanager
            def spec_server(arg,mode,log,*,witness_dir=None):
                with server(arg,mode,log,witness_dir=witness_dir):
                    if mode=='lighthead':
                        Path(log).write_text('[LightHead] TP1 speculative target_sampling ready M=[16, 128]\n'
                            '[LightHead] TP1 speculative draft ready M=[1, 32]\n'
                            '[LightHead] TP1 speculative target_sampling replay M=128\n'
                            '[LightHead] TP1 speculative draft replay M=32')
                    yield
            with patch.object(b,'server',spec_server),patch.object(b,'run_client',client),patch.object(b,'capture_command',return_value='fake'),patch.object(b.shutil,'which',return_value='vllm'),patch.object(b,'checkpoint_metadata',return_value={'vocab_size':100}):
                spec_root=b.run(a)
            self.assertEqual(calls,[('stock',True),('stock',False),('lighthead',False)])
            self.assertEqual(b.read(spec_root/'manifest.json')['speculative_evidence']['status'],'target_and_draft_replay')
            with (spec_root/'summary.csv').open() as f:rows=list(csv.DictReader(f))
            self.assertEqual(rows[0]['decoding'],'eagle3')
            self.assertEqual(rows[0]['acceleration_status'],'target_and_draft_replay')

            a.spec_shadow=True
            a.out=Path(d)/'shadow'
            calls.clear()
            @contextlib.contextmanager
            def shadow_server(arg,mode,log,*,witness_dir=None):
                self.assertEqual(b.server_env(arg,mode,base={})['LIGHTHEAD_SPEC_TARGET_SHADOW'],'1')
                with spec_server(arg,mode,log,witness_dir=witness_dir):
                    with Path(log).open('a') as f:
                        f.write('\n[LightHead] speculative target_sampling shadow checked=8 mismatch=0 rows=256 distribution=True tokens=True consensus=True\n[LightHead] TP1 speculative draft shadow checked=192 mismatch=0\n')
                    yield
            with patch.object(b,'server',shadow_server),patch.object(b,'run_client',client),patch.object(b,'capture_command',return_value='fake'),patch.object(b.shutil,'which',return_value='vllm'),patch.object(b,'checkpoint_metadata',return_value={'vocab_size':100}):
                shadow_root=b.run(a)
            self.assertEqual(calls,[('lighthead',False)])
            self.assertFalse((shadow_root/'summary.csv').exists())
            outcome=b.read(shadow_root/'shadow_accuracy.json')
            self.assertTrue(outcome['passed'])
            self.assertEqual(outcome['checked_rows'],256)
            self.assertEqual(outcome['draft_checked_rows'],192)
            self.assertEqual(outcome['draft_mismatched_steps'],0)

            a.spec_shadow=False
            a.spec_timing=True
            a.fused_restore=True
            a.spec_sparse_union=True
            a.out=Path(d)/'profile'
            calls.clear()
            @contextlib.contextmanager
            def profile_server(arg,mode,log,*,witness_dir=None):
                self.assertEqual(b.server_env(arg,mode,base={})['LIGHTHEAD_SPEC_TIMING'],'1')
                self.assertEqual(b.server_env(arg,mode,base={})['LIGHTHEAD_FUSED_RESTORE'],'1')
                self.assertEqual(b.server_env(arg,mode,base={})['LIGHTHEAD_SPEC_SPARSE_UNION'],'1')
                with spec_server(arg,mode,log,witness_dir=witness_dir):
                    with Path(log).open('a') as f:
                        f.write('\n[LightHead] spec timing target Q=128 samples=8 mismatches=0 refine_us=200 native_union_us=20\n')
                    yield
            with patch.object(b,'server',profile_server),patch.object(b,'run_client',client),patch.object(b,'capture_command',return_value='fake'),patch.object(b.shutil,'which',return_value='vllm'),patch.object(b,'checkpoint_metadata',return_value={'vocab_size':100}):
                profile_root=b.run(a)
            self.assertEqual(calls,[('lighthead',False)])
            self.assertFalse((profile_root/'summary.csv').exists())
            self.assertIn('native_union_us=20',(profile_root/'profile.log').read_text())






if __name__=='__main__':unittest.main()
