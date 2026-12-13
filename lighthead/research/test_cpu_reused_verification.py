"""CPU regressions for multi-C engine reuse and demo timing."""
import contextlib
import io
import os
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import unittest
from unittest.mock import patch

from lighthead.utils.common import read, write
from . import e2e_accuracy as e
from .serving_eval import evaluate_case


def settings(c, tp=1):
    return dict(model='/model', tp=tp, concurrency=c, max_m=16, waves=1,
                input_len=1, output_len=4, warmup_output_len=2, max_model_len=1024,
                seed=42, sample_k=20, seed_count=32, top_p=.95, temperature=.6,
                staggered=True, linear_backend='marlin', gpu_memory_utilization=.6,
                kv_cache_memory_bytes=4096, tp2_capacity_policy='reference',
                tp2_capacity=0, tp2_assets=None, tp_profile=False)


class ReuseTests(unittest.TestCase):
    def test_visible_devices(self):
        self.assertIn('CUDA_VISIBLE_DEVICES=0,1', e.visible_gpu_error(2,'0'))
        self.assertIsNone(e.visible_gpu_error(2,'4,5'))
        self.assertIsNone(e.visible_gpu_error(1,'GPU-abcd'))
        self.assertIsNone(e.visible_gpu_error(2,None))
        self.assertIsNotNone(e.visible_gpu_error(1,''))
        self.assertIsNotNone(e.visible_gpu_error(1,'-1'))

    def test_shared_settings(self):
        a,b=settings(1),settings(8)
        b.update(input_len=5,max_model_len=2048)
        k=e.shared_settings([a,b])
        self.assertEqual((k['concurrency'],k['max_m'],k['input_len'],k['max_model_len']),(8,8,5,2048))
        self.assertEqual(a['concurrency'],1)
        with self.assertRaises(ValueError): e.shared_settings([a,settings(8,2)])

    def test_parent_two_launches_and_separate_case_results(self):
        for reference in (None,):
            with self.subTest(reference=reference):
                self.check_parent_reuse(reference)

    def check_parent_reuse(self, reference):
        calls=[]
        def fake_worker(config,*args,**kwargs):
            cfg=read(config);calls.append(cfg)
            self.assertEqual(cfg['settings']['concurrency'],4)
            self.assertTrue(cfg['verification'])
            self.assertEqual(cfg['batch_invariant'],reference)
            for f in cfg['cases']:
                case=read(f);a=case['settings'];root=Path(case['root']);c=a['concurrency'];mode=case['mode']
                ids=[[17]*max(1,(j+1)*a['output_len']//c) for j in range(c)]
                n=sum(map(len,ids));fast=n if mode=='speed' else 0
                write(root/'tokens.json',ids);write(root/'texts.json',['answer']*c)
                write(root/'result.json',dict(complete=True,diagnostic_only=True,mode=mode,tokens=n,profile=False,
                      head_reference='vllm_batch_invariant' if reference else 'pytorch_native',effective_linear_backend='auto' if reference else a['linear_backend'],batch_invariant=reference,
                      coverage={str(m):dict(compact_fast=1) for m in range(1,c+1)},
                      compact_fast_tokens=fast,attempted_tokens=fast))
            return 0
        with tempfile.TemporaryDirectory() as d, patch.object(e,'run_worker',side_effect=fake_worker), patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'0'}), contextlib.redirect_stdout(io.StringIO()):
            dst=Path(d)/'out';work=[(settings(c),dict(prompts=[[1]]*(2*c))) for c in (1,2,4)]
            self.assertEqual(e.execute(dst,work,1,1,reference,show_progress=False),0)
            self.assertEqual([x['mode'] for x in calls],['stock','speed'])
            self.assertEqual(len(read(dst/'manifest.json')['jobs']),6)
            self.assertTrue(read(dst/'accuracy.json')['passed'])
            self.assertTrue(all(x['status']=='PASS_SINGLE_PAIR' for x in read(dst/'accuracy.json')['statuses']))

    def test_worker_case_reset_on_each_warmup(self):
        for reference in (None,):
            with self.subTest(reference=reference):
                self.check_worker_cases(reference)

    def check_worker_cases(self, reference):
        calls=[];counts={};shapes=[1,2]
        class FakeLLM:
            llm_engine=NS(has_unfinished_requests=lambda:False)
            def generate(self, prompts, params, **kw):
                c=len(prompts);calls.append(('generate',c));counts[f'lighthead_runtime_m{c}_route0']=counts.get(f'lighthead_runtime_m{c}_route0',0)+1
                return [NS(outputs=[NS(token_ids=[17]*p.max_tokens,text='answer')],prompt_token_ids=q['prompt_token_ids']) for q,p in zip(prompts,params)]
        def flush(reset=False):
            calls.append(('flush',reset))
            if reset:counts.clear()
            return {'counts':dict(counts),'loaded':{'lighthead_runtime':{'shared_workspace':False,'additional_allocated_bytes':1024,'additional_reserved_bytes':2048}}}
        llm=FakeLLM()
        with tempfile.TemporaryDirectory() as d:
            for c in (1,2):
                root=Path(d)/str(c);root.mkdir();a=settings(c);a['workload']=str(root/'workload.json')
                write(a['workload'],dict(prompts=[[1]]*(2*c)))
                cfg=dict(root=str(root),settings=a,mode='speed',verification=True,batch_invariant=reference,reference_timing=True)
                with contextlib.redirect_stdout(io.StringIO()):
                    evaluate_case(cfg,llm,NS,{'linear_backend':'auto' if reference else 'marlin'},flush,shapes,[],[],root,lambda x:None)
                r=read(root/'result.json');self.assertEqual(r['compact_fast_tokens'],c)
                self.assertTrue(r['reference_timing_only']);self.assertGreater(r['reference_seconds'],0)
                self.assertNotIn('tok_s',r)
                self.assertEqual(r['head_reference'],'vllm_batch_invariant' if reference else 'pytorch_native')
                self.assertEqual(read(root/'texts.json'),['answer']*c)
            self.assertEqual(calls,[('generate',1),('flush',True),('generate',1),('flush',False),('generate',2),('flush',True),('generate',2),('flush',False)])

    def test_timing_print(self):
        a=dict(result=dict(reference_timing_only=True,reference_seconds=2,reference_tok_s=20))
        b=dict(result=dict(reference_timing_only=True,reference_seconds=1,reference_tok_s=40))
        out=io.StringIO()
        with contextlib.redirect_stdout(out): e.print_demo_timing(a,b)
        self.assertIn('2.000x',out.getvalue());self.assertIn('excludes load/warmup',out.getvalue())

if __name__=='__main__':unittest.main()
