"""CPU integration tests for dynamic evaluation and plugin deployment (no CUDA)."""
import csv,json,os,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch,Mock
from lighthead.evaluate import parser
from lighthead.integration.vllm.offline import engine_args,lengths,LightHeadTP1WorkerExtension
from lighthead.integration.tensor_parallel.plan import capacity_for_m
from lighthead.integration.plugin_cli import command,check_run,export_profile,profile_env
from lighthead.native.lt_backend.cache import identity_config
from lighthead.utils.common import write

class TestPlugin(unittest.TestCase):
    def test_cli(self):
        p=parser();self.assertIsNone(p.parse_args([]).tp_staggered)
        self.assertTrue(p.parse_args(['--tp','1','--dynamic-m']).tp_staggered)
        self.assertFalse(p.parse_args(['--tp','2','--fixed-m']).tp_staggered)
        self.assertEqual(p.parse_args([]).tp_strategy,'full_gather_graph')
        self.assertTrue(p.parse_args(['--tp-staggered']).tp_staggered)
        self.assertFalse(p.parse_args(['--no-tp-adaptive-capacity']).tp_adaptive_capacity)
    def test_lengths(self):
        for c in range(1,17):
            ls=lengths(c,512,True);self.assertEqual(ls,[max(1,(i+1)*512//c) for i in range(c)])
            self.assertEqual(lengths(c,512,False),[512]*c)
            self.assertEqual(set(sum(n>i for n in ls) for i in range(512)),set(range(1,c+1)))
    def test_caps(self):
        self.assertEqual([capacity_for_m(m,1024,True) for m in (1,2,3,4,8,9,16)],[256,256,512,512,512,1024,1024])
        self.assertEqual(capacity_for_m(1,1024,True,wire=512),512)
        self.assertEqual(capacity_for_m(1,128,True),128)
        self.assertEqual(capacity_for_m(1,1024,False),1024)
    def test_engine_args(self):
        a=dict(model='/models/qwen',concurrency=4,input_len=128,output_len=512,linear_backend='marlin',gpu_memory_utilization=.6,kv_cache_memory_bytes=2**32)
        kw=engine_args(a);self.assertEqual(kw['tensor_parallel_size'],1);self.assertEqual(kw['max_num_seqs'],4);self.assertEqual(kw['max_model_len'],1024)
        kw.update(enable_batch_sharded_sampling=False,enable_flashinfer_autotune=False,worker_extension_cls='example.Worker')
        cmd=command(kw);self.assertEqual(cmd[:3],['vllm','serve','/models/qwen']);self.assertIn('--disable-prefix-caching',cmd);self.assertIn('--disable-batch-sharded-sampling',cmd);self.assertIn('--disable-flashinfer-autotune',cmd);self.assertIn('--no-async-scheduling',cmd)
        self.assertEqual(json.loads(cmd[cmd.index('--compilation-config')+1]),kw['compilation_config'])
    def test_named_rpc(self):
        with patch('lighthead.integration.vllm.live.flush_worker',return_value={'mode':'speed'}) as fn:
            self.assertEqual(LightHeadTP1WorkerExtension().lighthead_tp1_flush_diagnostics(True),{'mode':'speed'});fn.assert_called_once_with(True)
    def test_cache_excludes_workload(self):
        self.assertEqual(identity_config(dict(asset='a',offline_bench={'waves':3},root='b')),dict(asset='a'))
    def fixture(self,root,paired=True):
        root=Path(root);run=root/'run';run.mkdir();model=root/'model';model.mkdir();speed=run/'speed';speed.mkdir();evidence=root/'evidence';evidence.mkdir()
        ms=[1,2];key={'test':'identity'};cfg=dict(mode='speed',root=str(speed),batch_sizes=ms,bench={},strategy='full_gather_graph',staggered=True,evidence=str(evidence),min_audit_batches=16)
        args=engine_args(dict(model=str(model),concurrency=2,input_len=128,output_len=512,linear_backend='marlin',gpu_memory_utilization=.6,kv_cache_memory_bytes=2**32),2);args['enable_batch_sharded_sampling']=False
        write(run/'manifest.json',{'complete':True});write(speed/'config.json',cfg);write(speed/'engine_args.json',args)
        for r in range(2):
            shapes={str(m):dict(audited=32,sparse=32,sparse_global_fast=32,both_sparse_global_fast=32,compact_certified=32,global_fast=32) for m in ms}
            write(evidence/f'rank{r}.json',dict(complete=True,key=key,bad=0,shapes=shapes));write(speed/f'rank{r}.json',dict(key=key,bad=0,shapes=shapes,meta=dict(ready=True,collective_graph_shapes=ms,profiler_qualification=False)))
        with (run/'comparison.csv').open('w') as f:
            fields=['mode','audit_bad','exact_sequences','total_sequences','matching_token_positions','total_tokens'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
            for mode in ('stock','audit','speed'):w.writerow(dict(mode=mode,audit_bad=0,exact_sequences=2 if paired or mode=='stock' else 1,total_sequences=2,matching_token_positions=32 if paired or mode=='stock' else 30,total_tokens=32))
        return run,cfg,args
    def test_export_tp2(self):
        with tempfile.TemporaryDirectory() as t:
            run,cfg,args=self.fixture(t);out=export_profile(run,Path(t)/'profile');d=json.loads((out/'runtime.json').read_text());self.assertEqual({k:v for k,v in d.items() if k!='root'},{k:v for k,v in cfg.items() if k!='root'});self.assertIn('exec vllm serve', (out/'serve.sh').read_text());self.assertTrue(json.loads((out/'profile.json').read_text())['paired_exact'])
    def test_export_refuses_divergence(self):
        with tempfile.TemporaryDirectory() as t:
            run,_,_=self.fixture(t,paired=False)
            with self.assertRaisesRegex(ValueError,'paired generation diverged'):check_run(run)
            self.assertFalse(check_run(run,True)[2])
    def test_export_refuses_missing_coverage(self):
        with tempfile.TemporaryDirectory() as t:
            run,_,_=self.fixture(t);p=run/'speed/rank0.json';d=json.loads(p.read_text());d['shapes']['2']['global_fast']=0;write(p,d)
            with self.assertRaisesRegex(ValueError,'coverage'):check_run(run)
    def test_plugin_noop(self):
        from lighthead.integration.bootstrap import register
        with patch.dict(os.environ,{},clear=True):register()
    def test_plugin_profile_resolution(self):
        from lighthead.integration.bootstrap import register
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'runtime.json';write(p,dict(mode='speed',root=t,bench={},strategy='full_gather_graph'))
            with patch.dict(os.environ,profile_env(p),clear=True),patch('lighthead.integration.tensor_parallel.live.install') as hook:
                register();self.assertEqual(os.environ['LIGHTHEAD_TP_CONFIG'],str(p));hook.assert_called_once()
            with patch.dict(os.environ,{'LIGHTHEAD_PLUGIN_CONFIG':str(p)},clear=True):
                with self.assertRaisesRegex(RuntimeError,'mismatched'):register()

if __name__=='__main__':unittest.main(verbosity=2)
