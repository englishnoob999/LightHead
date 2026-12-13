import copy
import unittest
from lighthead.research.e2e_accuracy import compare_runs

class E2EAccuracyTests(unittest.TestCase):
    def setUp(self):
        trace={(10,0):dict(hidden='a',dtype='torch.float16',batch=[(10,0,1)],m=1,shape=[1,4096]),
               (10,1):dict(hidden='b',dtype='torch.float16',batch=[(10,1,2)],m=1,shape=[1,4096])}
        self.base=dict(requests=[dict(seed=10,prompt=[1])],settings={'tp':2},tokens=[[2,3]],texts=['hello'],traces=[copy.deepcopy(trace),copy.deepcopy(trace)],complete=True,missing=[],result=dict(compact_fast_tokens=0,attempted_tokens=0))
        self.speed=copy.deepcopy(self.base);self.speed['result']=dict(compact_fast_tokens=2,attempted_tokens=2)
    def check(self):return compare_runs(self.base,self.speed)[0]
    def test_pass(self):
        r=self.check();self.assertEqual(r['status'],'PASS');self.assertEqual(r['hidden_matching'],2);self.assertEqual(r['exact_text_sequences'],1)
    def test_hidden_diff_even_with_matching_text(self):
        self.speed['traces'][1][(10,1)]['hidden']='c';self.assertEqual(self.check()['status'],'HIDDEN_DIFF')
    def test_missing_rank_row(self):
        del self.speed['traces'][1][(10,1)];self.assertEqual(self.check()['status'],'INCOMPLETE')
    def test_missing_fast_shape(self):
        self.speed['missing']=[1];self.assertEqual(self.check()['status'],'INCOMPLETE')
    def test_same_hidden_first_divergence(self):
        self.speed['tokens'][0][0]=4;self.speed['traces'][0][(10,1)]['hidden']='c';self.assertEqual(self.check()['status'],'MISMATCH');self.assertEqual(self.check()['first_token_diff_same_hidden'],1)
    def test_upstream_divergence(self):
        self.speed['tokens'][0][0]=4;self.speed['traces'][0][(10,0)]['hidden']='c';self.assertEqual(self.check()['status'],'HIDDEN_DIFF')
    def test_text_mismatch(self):
        self.speed['texts']=['other'];self.assertEqual(self.check()['status'],'MISMATCH')
    def test_config_diff(self):
        self.speed['settings']['tp']=1
        with self.assertRaises(ValueError):self.check()

class LightweightTests(unittest.TestCase):
    setUp=E2EAccuracyTests.setUp
    check=E2EAccuracyTests.check
    # Explicitly exercise the no-trace path separately, without changing the
    # existing detailed diagnostic tests.
    def test_no_trace_match(self):
        self.base['traces']=[];self.speed['traces']=[]
        r=self.check();self.assertEqual(r['status'],'PASS');self.assertIsNone(r['hidden_all_equal']);self.assertEqual(r['hidden_checked'],0)
    def test_no_trace_mismatch(self):
        self.base['traces']=[];self.speed['traces']=[];self.speed['tokens'][0][0]=7
        self.assertEqual(self.check()['status'],'MISMATCH')
    def test_no_trace_missing_fast(self):
        self.base['traces']=[];self.speed['traces']=[];self.speed['missing']=[1]
        self.assertEqual(self.check()['status'],'INCOMPLETE')

class LightweightCLITests(unittest.TestCase):
    def test_default_direct(self):
        from unittest.mock import patch
        from . import e2e_accuracy as e
        with patch.object(e,'direct_workloads',return_value=[]) as w,patch.object(e,'execute',return_value=0) as run:
            e.main(['--model','model','--out','out','--assume-rn'])
            a=w.call_args.args[0];self.assertEqual((a.stock_repeats,a.speed_repeats,a.waves,a.output_len),(1,1,1,128))
            self.assertFalse(run.call_args.kwargs['trace_hidden'])
            self.assertIsNone(run.call_args.args[4])
            with self.assertRaises(SystemExit):e.main(['--model','model','--out','out','--assume-rn','--batch-invariant'])
    def test_replay_defaults_and_overrides(self):
        from unittest.mock import patch
        from . import e2e_accuracy as e
        with patch.object(e,'source_workloads',return_value=[]),patch.object(e,'execute',return_value=0) as run:
            e.main(['--from-run','old','--out','out','--assume-rn'])
            self.assertEqual(run.call_args.args[2:4],(1,1));self.assertFalse(run.call_args.kwargs['trace_hidden'])
            e.main(['--from-run','old','--out','out','--assume-rn','--trace-hidden','--stock-repeats','2'])
            self.assertEqual(run.call_args.args[2],2);self.assertTrue(run.call_args.kwargs['trace_hidden'])
    def test_load_without_trace_files(self):
        import tempfile
        from pathlib import Path
        from lighthead.utils.common import write
        from .e2e_accuracy import load_run
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);work=root/'workload.json';write(work,dict(prompts=[[1],[2]]))
            a=dict(tp=1,concurrency=1,waves=1,output_len=2,staggered=True,seed=42,workload=str(work))
            write(root/'config.json',dict(settings=a,mode='speed',batch_invariant=None,trace=False))
            write(root/'result.json',dict(head_reference='pytorch_native',effective_linear_backend='marlin',batch_invariant=None,complete=True,diagnostic_only=True,profile=False,mode='speed',tokens=2,coverage={'1':{'compact_fast':1}},compact_fast_tokens=1,attempted_tokens=1))
            write(root/'tokens.json',[[3,4]]);write(root/'texts.json',['actual'])
            run=load_run(root,1,'speed',None);self.assertTrue(run['complete']);self.assertEqual(run['traces'],[]);self.assertEqual(run['missing'],[])
    def test_shortened_replay(self):
        from .e2e_accuracy import shorten_workloads
        a=dict(concurrency=2,waves=4,output_len=512,warmup_output_len=64,input_len=128,max_model_len=1024)
        bank=dict(prompts=[[i] for i in range(10)])
        x,b=next(shorten_workloads([(a,bank)],1,128,16))
        self.assertEqual(x['waves'],1);self.assertEqual(x['output_len'],128);self.assertEqual(b['prompts'],bank['prompts'][:4]);self.assertEqual(a['waves'],4)

if __name__=='__main__':unittest.main()
