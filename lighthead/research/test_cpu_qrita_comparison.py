"""Three-arm controller and dispatch witness tests, no GPU required."""
import contextlib
import csv
import io
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from . import serving_eval as s
from .qrita_offline import DispatchWitness
from lighthead.utils.common import read,write
from lighthead.integration.vllm.offline import lengths


def fake_qrita(logits,k,p,*args,**kwargs):
    # Qrita fixture: pass through without altering the tensor.
    return logits


class QritaTests(unittest.TestCase):
    def test_witness_restore_and_dispatch_gate(self):
        ops=NS(HAS_TRITON=True,apply_top_k_top_p_triton=fake_qrita)
        torch=NS(float32='f32',cuda=NS(is_current_stream_capturing=lambda:False))
        w=DispatchWitness(ops,torch);w.arm('warmup_c1')
        logits=NS(is_cuda=True,dtype='f32',shape=(1,100))
        ns={'__name__':'vllm.v1.worker.gpu.sample.sampler','ops':ops,'logits':logits}
        exec('out=ops.apply_top_k_top_p_triton(logits,1,1)',ns)
        self.assertIs(ns['out'],logits)
        with self.assertRaises(RuntimeError):w.evidence(1,100)
        w.restore();self.assertIs(ops.apply_top_k_top_p_triton,fake_qrita)
        self.assertTrue(w.evidence(1,100)['confirmed'])
        for c,v in ((2,100),(1,99)):
            with self.assertRaises(RuntimeError):w.evidence(c,v)
    def test_module_qualified_dispatch_witness(self):
        nested=NS(apply_top_k_top_p_triton=fake_qrita)
        ns={'topk_topp_triton':nested}
        exec('def apply_top_k_top_p(logits,k,p): return topk_topp_triton.apply_top_k_top_p_triton(logits,k,p)',ns)
        ops=NS(HAS_TRITON=True,topk_topp_triton=nested,
               apply_top_k_top_p=ns['apply_top_k_top_p'])
        # Even if a stale flat re-export exists, capture the module call.
        ops.apply_top_k_top_p_triton=fake_qrita
        torch=NS(float32='f32',cuda=NS(is_current_stream_capturing=lambda:False))
        w=DispatchWitness(ops,torch);w.arm('warmup_c32')
        logits=NS(is_cuda=True,dtype='f32',shape=(32,100))
        caller={'__name__':'vllm.v1.worker.gpu.sample.sampler','ops':ops,'logits':logits}
        exec('out=ops.apply_top_k_top_p(logits,20,.95)',caller)
        self.assertIs(caller['out'],logits)
        self.assertIs(ops.apply_top_k_top_p_triton,fake_qrita)
        w.restore()
        self.assertIs(nested.apply_top_k_top_p_triton,fake_qrita)
        self.assertTrue(w.evidence(32,100)['confirmed'])

    def test_cleanup_without_flat_sampler_reexport(self):
        nested=NS(apply_top_k_top_p_triton=fake_qrita)
        ops=NS(HAS_TRITON=True,topk_topp_triton=nested)
        torch=NS(float32='f32',cuda=NS(is_current_stream_capturing=lambda:False))
        w=DispatchWitness(ops,torch)
        w.arm('startup')
        w.restore_if_armed()
        self.assertIs(nested.apply_top_k_top_p_triton,fake_qrita)
        # Normal warmup has already restored the function before timing.
        w.restore_if_armed()
        self.assertIs(nested.apply_top_k_top_p_triton,fake_qrita)

    def test_vendor_source_without_attribution(self):
        ops=NS(HAS_TRITON=True,apply_top_k_top_p_triton=fake_qrita)
        torch=NS(float32='f32',cuda=NS(is_current_stream_capturing=lambda:False))
        with tempfile.TemporaryDirectory() as d:
            source=Path(d)/'topk_topp_triton.py'
            source.write_text('def apply_top_k_top_p_triton(logits,k,p): return logits\n')
            with patch('lighthead.research.qrita_offline.inspect.getsourcefile',return_value=str(source)):
                w=DispatchWitness(ops,torch)
            w.arm('warmup_c1')
            caller={'__name__':'vllm.v1.worker.gpu.sample.sampler','ops':ops,
                    'logits':NS(is_cuda=True,dtype='f32',shape=(1,100))}
            exec('out=ops.apply_top_k_top_p_triton(logits,20,.95)',caller)
            w.restore()
            evidence=w.evidence(1,100)
            self.assertTrue(evidence['confirmed'])
            self.assertFalse(evidence['qrita_source_marker'])
            self.assertEqual(evidence['implementation'],'native_triton_top_k_top_p')

    def test_missing_triton_dispatch_rejected(self):
        with self.assertRaisesRegex(RuntimeError,'not found'):
            DispatchWitness(NS(HAS_TRITON=True),NS())

    def test_three_arm_controller_and_equality_reference(self):
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            seen=[]
            def fake_worker(path,*args,**kw):
                cfg=read(path);mode=cfg['mode'];seen.append(mode)
                for f in cfg.get('cases',[path]):
                    case=read(f);a=case['settings'];root=Path(case['root']);c=a['concurrency']
                    n=lengths(c,a['output_len'],a['staggered']);total=sum(n)
                    write(root/'tokens.json',[[9 if mode=='qrita' else 7]*x for x in n]);write(root/'texts.json',[mode if mode=='qrita' else 'same']*c)
                    write(root/'result.json',dict(complete=True,mode=mode,tokens=total,tok_s={'stock':100.,'speed':120.,'qrita':110.}[mode],compact_fast_tokens=total if mode=='speed' else 0,attempted_tokens=total if mode=='speed' else 0,coverage={str(m):dict(compact_fast=1) for m in range(1,c+1)},qrita_dispatch_confirmed=mode=='qrita'))
                    if mode=='qrita':write(root/'qrita_evidence.json',dict(confirmed=True,restored_before_timing=True,dispatches=[{'shape':[c,100]}]))
                return 0
            a=s.parser(False).parse_args(['--compare-qrita','--model','model','--out',d+'/out','--batch-sizes','1','2','--waves','1','--output-len','4','--vanilla-repeats','2','--speed-repeats','2'])
            with patch('lighthead.research.serving_eval.subprocess.run',return_value=NS(returncode=0,stdout='1\n',stderr='')),patch('lighthead.integration.vllm.contract.resolve_evaluation_model',return_value=(Path(d),{})),patch('lighthead.integration.vllm.workload.bank_tokens',side_effect=lambda a,c,n:[[1]]*n),patch('lighthead.research.e2e_accuracy.run_worker',side_effect=fake_worker),patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'0','VLLM_ENABLE_V1_MULTIPROCESSING':'0'}):
                root=s.run(a)
            self.assertEqual(seen,['stock','stock','speed','speed','qrita','qrita']);self.assertTrue(s.verify_run(root))
            with (root/'qrita_comparison.csv').open() as f:rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),2);self.assertAlmostEqual(float(rows[0]['lighthead_vs_qrita_pct']),100*(120/110-1));self.assertEqual(rows[0]['qrita_repeats'],'2')
            with (root/'summary.csv').open() as f:rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),4);self.assertTrue(all(r['status']=='MATCH' for r in rows))
            (root/'c1/qrita1/qrita_evidence.json').unlink()
            with self.assertRaises(OSError):s.verify_run(root)
    def test_reject_multiprocessing(self):
        a=s.parser(False).parse_args(['--compare-qrita'])
        with patch.dict(os.environ,{'VLLM_ENABLE_V1_MULTIPROCESSING':'1'}):
            with self.assertRaisesRegex(ValueError,'MULTIPROCESSING'):s.run(a)

if __name__=='__main__':unittest.main(verbosity=2)
