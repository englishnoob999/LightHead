"""Combined throughput/equality: CPU controller and worker-case regressions."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from . import serving_eval as s
from .test_cpu_reused_verification import settings
from lighthead.utils.common import read, write
from lighthead.integration.vllm.offline import lengths


class CombinedTests(unittest.TestCase):
    def test_mode_presets(self):
        speed=s.apply_benchmark_mode(s.parser(False).parse_args([]))
        self.assertEqual((speed.rescore_backend,speed.fixed_m,speed.per_c_engine,speed.stock_repeats,speed.require_match),('lt',True,False,1,False))
        for args in (['--mode','match'],['--rescore-backend','torch-native']):
            with self.assertRaises(SystemExit):s.parser(False).parse_args(args)

    def test_benchmark_requires_explicit_multiprocessing_setting(self):
        from lighthead.integration.defaults import benchmark_multiprocessing_override
        import sys
        for value in (None,'1','true',''):
            env={} if value is None else {'VLLM_ENABLE_V1_MULTIPROCESSING':value}
            with self.subTest(value=value),patch.dict(os.environ,env,clear=True):
                with self.assertRaisesRegex(ValueError,'VLLM_ENABLE_V1_MULTIPROCESSING=0.*--allow-multiprocessing'):
                    benchmark_multiprocessing_override()
                self.assertTrue(benchmark_multiprocessing_override(True))
                a=s.parser(False).parse_args(['--model','model','--out','unused'])
                with patch('lighthead.research.serving_eval.subprocess.run') as run:
                    with self.assertRaisesRegex(ValueError,'--allow-multiprocessing'):
                        s.run(a)
                    run.assert_not_called()
                with patch.object(sys,'argv',['benchmark_speed.py','--model','model','--out','unused']), \
                     contextlib.redirect_stderr(io.StringIO()) as error, \
                     patch.object(s,'run') as run:
                    with self.assertRaises(SystemExit) as exc:
                        s.main()
                    self.assertEqual(exc.exception.code,2)
                    self.assertIn('VLLM_ENABLE_V1_MULTIPROCESSING=0',error.getvalue())
                    self.assertIn('--allow-multiprocessing',error.getvalue())
                    run.assert_not_called()
        with patch.dict(os.environ,{'VLLM_ENABLE_V1_MULTIPROCESSING':'0'},clear=True):
            self.assertFalse(benchmark_multiprocessing_override())
            self.assertFalse(benchmark_multiprocessing_override(True))

        # Reading existing results does not start an engine and therefore
        # must work without the environment setting.
        with patch.dict(os.environ,{},clear=True), \
             patch.object(sys,'argv',['verify_sequences.py','--from-run','old-run']), \
             patch.object(s,'verify_run',return_value=True) as verify_run:
            self.assertEqual(s.main(verify=True),0)
            verify_run.assert_called_once_with(Path('old-run'),None)

    def test_fixed_batch_repeat_controller(self):
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            seen=[]
            def fake_worker(path,*args,**kwargs):
                cfg=read(path);a=cfg['settings'];root=Path(cfg['root']);mode=cfg['mode'];c=a['concurrency']
                self.assertEqual(a['benchmark_mode'],'speed');self.assertEqual(a['rescore_backend'],'lt')
                self.assertFalse(a['staggered']);self.assertNotIn('cases',cfg);self.assertTrue(cfg['timed_benchmark'])
                self.assertFalse(cfg.get('trace',False));seen.append(mode)
                n=c*a['output_len'];write(root/'tokens.json',[[7]*a['output_len'] for _ in range(c)]);write(root/'texts.json',['answer']*c)
                write(root/'result.json',dict(complete=True,diagnostic_only=False,profile=False,mode=mode,tokens=n,tok_s=100.,compact_fast_tokens=n if mode=='speed' else 0,attempted_tokens=n if mode=='speed' else 0,coverage={str(c):dict(compact_fast=1)}))
                return 0
            a=s.parser(False).parse_args(['--fixed-m','--per-c-engine','--vanilla-repeats','2','--require-match','--model','model','--out',d+'/out','--batch-sizes','1','2','--waves','1','--input-len','1','--output-len','4'])
            with patch('lighthead.research.serving_eval.subprocess.run',return_value=NS(returncode=0,stdout='1\n',stderr='')),patch('lighthead.integration.vllm.contract.resolve_evaluation_model',return_value=(Path(d),{})),patch('lighthead.integration.vllm.workload.bank_tokens',side_effect=lambda a,c,n:[[1]]*n),patch('lighthead.research.e2e_accuracy.run_worker',side_effect=fake_worker),patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'0','VLLM_ENABLE_V1_MULTIPROCESSING':'0'}):
                root=s.run(a)
            self.assertEqual(seen,['stock','stock','speed']*2)
            self.assertTrue(s.verify_run(root));self.assertEqual(read(root/'manifest.json')['benchmark_mode'],'speed')
            base_path=root/'c2/stock1/result.json'
            speed_path=root/'c2/speed1/result.json'
            base_result=read(base_path);speed_result=read(speed_path)
            write(base_path,dict(base_result,reference_precision=[{'current':{'tf32':False}}]))
            write(speed_path,dict(speed_result,reference_precision=[{'current':{'tf32':True}}]))
            with self.assertRaisesRegex(ValueError,'reference precision differ'):
                s.verify_run(root)
            write(base_path,base_result);write(speed_path,speed_result)
            import csv
            with (root/'summary.csv').open() as f:rows=list(csv.DictReader(f))
            self.assertTrue(all(r['benchmark_mode']=='speed' and r['status']=='MATCH' and r['diagnostic_status']=='MATCH_OBSERVED' and float(r['token_match_pct'])==100. for r in rows))
            write(root/'c2/stock2/tokens.json',[[8]*4,[7]*4]);self.assertFalse(s.verify_run(root))
            with (root/'summary.csv').open() as f:rows=list(csv.DictReader(f))
            self.assertEqual(rows[1]['status'],'MATCH');self.assertEqual(rows[1]['diagnostic_status'],'STOCK_NONDETERMINISTIC')
            write(root/'c2/speed1/tokens.json',[[9]*4,[7]*4]);self.assertFalse(s.verify_run(root))
            with (root/'summary.csv').open() as f:rows=list(csv.DictReader(f))
            self.assertEqual(rows[1]['status'],'UNMATCH');self.assertEqual(rows[1]['diagnostic_status'],'STOCK_NONDETERMINISTIC')

    def test_shared_and_per_c_engines(self):
        for legacy in (False, True):
            with self.subTest(per_c=legacy), tempfile.TemporaryDirectory() as d:
                calls=[]
                def fake_worker(path, *args, **kwargs):
                    cfg=read(path);calls.append(cfg)
                    self.assertTrue(cfg['timed_benchmark'])
                    self.assertFalse(cfg.get('trace',False))
                    self.assertFalse(cfg.get('stream',False))
                    for f in cfg.get('cases',[path]):
                        case=read(f);a=case['settings'];root=Path(case['root']);c=a['concurrency'];mode=case['mode']
                        self.assertTrue(a['fixed_m']);self.assertFalse(a['staggered'])
                        self.assertEqual(a['head_shapes'],[1,2,4])
                        n=lengths(c,a['output_len'],a['staggered']);self.assertEqual(n,[a['output_len']]*c);ids=[[7]*x for x in n];total=sum(n)
                        write(root/'tokens.json',ids);write(root/'texts.json',['answer']*c)
                        write(root/'result.json',dict(complete=True,diagnostic_only=False,profile=False,mode=mode,tokens=total,
                            tok_s=110.0 if mode=='speed' else 100.0,compact_fast_tokens=total if mode=='speed' else 0,
                            attempted_tokens=total if mode=='speed' else 0,coverage={str(m):dict(compact_fast=1) for m in range(1,c+1)}))
                    return 0
                a=s.parser(False).parse_args(['--model','JunHowie/Qwen3-8B-GPTQ-Int4','--out',d+'/out','--batch-sizes','1','2','4','--waves','1','--output-len','4','--max-model-len','1024','--warmup-output-len','2'])
                a.per_c_engine=legacy
                a.allow_multiprocessing=legacy
                with patch('lighthead.research.serving_eval.subprocess.run',return_value=NS(returncode=0,stdout='1\n',stderr='')),patch('lighthead.integration.vllm.contract.resolve_evaluation_model',return_value=(Path(d),{})) as resolve,patch('lighthead.integration.vllm.workload.bank_tokens',side_effect=lambda a,c,n:[[1]]*n),patch('lighthead.research.e2e_accuracy.run_worker',side_effect=fake_worker),patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'0','VLLM_ENABLE_V1_MULTIPROCESSING':'1' if legacy else '0'}),contextlib.redirect_stdout(io.StringIO()):
                    root=s.run(a);self.assertTrue(s.verify_run(root))
                    manifest=read(root/'manifest.json')
                    self.assertEqual(manifest['multiprocessing_override'],legacy)
                    self.assertTrue(manifest['fixed_m'])
                    self.assertEqual(manifest['vllm_enable_v1_multiprocessing'],'1' if legacy else '0')
                    self.assertEqual(read(root/'token_comparison.json')['multiprocessing_override'],legacy)
                    resolve.assert_called_once_with('JunHowie/Qwen3-8B-GPTQ-Int4',performance=True)
                    self.assertTrue(all(c['settings']['model']==d for c in calls))
                    self.assertEqual(len(calls),6 if legacy else 2)
                    self.assertEqual(len(read(root/'manifest.json')['jobs']),6)
                    import csv
                    with (root/'summary.csv').open() as f:rows=list(csv.DictReader(f))
                    self.assertEqual(len(rows),3);self.assertTrue(all(float(r['token_match_pct'])==100 and float(r['text_match_pct'])==100 and r['status']=='MATCH' and r['diagnostic_status']=='MATCH_NO_STOCK_REPEAT' for r in rows))
                    # Text mismatch must not disappear behind equal token IDs.
                    write(root/'c2/speed1/texts.json',['different','answer']);self.assertFalse(s.verify_run(root))
                    with (root/'summary.csv').open() as f:rows=list(csv.DictReader(f))
                    self.assertEqual(rows[1]['status'],'UNMATCH');self.assertEqual(rows[1]['diagnostic_status'],'MISMATCH')
                    write(root/'c2/speed1/texts.json',['answer','answer']);z=read(root/'c2/speed1/result.json');z['coverage']['2']['compact_fast']=0;write(root/'c2/speed1/result.json',z)
                    self.assertFalse(s.verify_run(root))
                    with (root/'summary.csv').open() as f:rows=list(csv.DictReader(f))
                    self.assertEqual(rows[1]['status'],'MATCH');self.assertEqual(rows[1]['diagnostic_status'],'INCOMPLETE')
    def test_timed_case_keeps_texts_and_no_trace(self):
        counts={}
        class FakeLLM:
            llm_engine=NS(has_unfinished_requests=lambda:False)
            def generate(self,prompts,params,**kw):
                self.n=len(prompts);counts['lighthead_runtime_m1_route0']=1;counts['lighthead_runtime_m1_attempted']=1
                return [NS(outputs=[NS(token_ids=[7]*p.max_tokens,text='English text')],prompt_token_ids=q['prompt_token_ids']) for p,q in zip(params,prompts)]
        def flush(reset=False):
            if reset:counts.clear()
            return {'counts':dict(counts),'loaded':{'lighthead_runtime':{'shared_workspace':False,'additional_allocated_bytes':1024,'additional_reserved_bytes':2048}}}
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            root=Path(d);a=settings(1);a['workload']=str(root/'workload.json');write(a['workload'],dict(prompts=[[1],[2]]))
            s.evaluate_case(dict(root=d,settings=a,mode='speed',timed_benchmark=True),FakeLLM(),NS,{'linear_backend':'marlin'},flush,[1],[],[],root,lambda _:None)
            z=read(root/'result.json');self.assertGreater(z['tok_s'],0);self.assertFalse(z['diagnostic_only']);self.assertEqual(read(root/'texts.json'),['English text']);self.assertEqual(z['additional_allocated_bytes_per_rank'],[1024]);self.assertEqual(z['additional_reserved_bytes_per_rank'],[2048]);self.assertFalse(z['workspace_shared_active'])
    def test_trace_reports_difference_from_timed_source_even_when_trace_matches(self):
        from .divergence import report
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            root=Path(d)
            timed=root/'timed'
            traced=root/'traced'
            timed.mkdir();traced.mkdir()
            workload=root/'workload.json'
            write(workload,dict(prompts=[[1],[2]]))
            settings=dict(seed=123,tp=1,workload=str(workload))
            contract=[dict(at_model_load={'tf32':False},current={'tf32':False})]
            jobs=[]
            for mode in ('stock','speed'):
                path=f'c1/{mode}1'
                jobs.append(dict(c=1,mode=mode,repeat=1,name=mode+'1',path=path,returncode=0))
                for base in (timed,traced):
                    folder=base/path
                    folder.mkdir(parents=True)
                    write(folder/'config.json',dict(settings=settings))
                    write(folder/'result.json',dict(reference_only=mode=='stock',reference_precision=contract))
                    token=8 if base==timed and mode=='stock' else 7
                    write(folder/'tokens.json',[[token]])
                row=dict(seed=124,pos=0,input=2,hidden='hash',token=7,sampled=1,rejected=0)
                record=dict(rows=[row],step=1,m=1,shape=[1,2],dtype='fp16',shadow_requested=False)
                (traced/path/'trace_rank0.jsonl').write_text(json.dumps(record)+'\n')
            write(timed/'manifest.json',dict(complete=True,jobs=jobs))
            write(traced/'manifest.json',dict(complete=True,jobs=jobs,source_run=str(timed)))
            report(traced)
            result=read(traced/'divergence.json')
            self.assertEqual(result['first_differences'],[])
            self.assertEqual([x['exact'] for x in result['source_comparisons']],[False,True])
            self.assertTrue(all(x['precision_recorded'] for x in result['source_comparisons']))
            self.assertEqual(len((traced/'first_diffs.csv').read_text().splitlines()),1)
            bad=traced/'c1/stock1/result.json'
            write(bad,dict(read(bad),reference_only=False))
            with self.assertRaisesRegex(ValueError,'reference initialization differ'):
                report(traced)

    def test_english_demo_prompts(self):
        p=Path(__file__).resolve().parents[2]/'scripts'/'demo_prompts.json'
        self.assertTrue(all(t.isascii() and '/no_think' in t for t in json.loads(p.read_text())))

if __name__=='__main__':unittest.main(verbosity=2)
