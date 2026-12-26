import contextlib
from pathlib import Path
from types import SimpleNamespace as NS
import json
import tempfile
import unittest
from unittest.mock import patch
from . import nccl_group_control as control,decode_stage_benchmark as bench,server_benchmark as b


class ControlTests(unittest.TestCase):
    def test_group_created_after_real_capture_once_and_retained(self):
        calls=[];group=object()
        class Runner:
            cudagraph_manager=NS(needs_capture=lambda:True)
            def capture_model(self,*,profile_only=False):
                calls.append(('graph',profile_only));return 123
        target=Runner();other=Runner()
        def create(r):
            self.assertIs(r,target);calls.append(('group',));return group
        state=control.after_capture(target,create,rank=1)
        self.assertEqual(target.capture_model(profile_only=True),123)
        self.assertEqual(other.capture_model(),123)
        self.assertFalse(state)
        self.assertEqual(target.capture_model(),123)
        self.assertIs(state['group'],group)
        self.assertEqual(target.capture_model(),123)
        self.assertEqual(calls,[('graph',True),('graph',False),('graph',False),('group',),('graph',False)])

    def test_graph_control_retains_resources(self):
        class Runner:
            cudagraph_manager=NS(needs_capture=lambda:True)
            def capture_model(self,*,profile_only=False):return 512
        runner=Runner();resources=(object(),[object(),object()])
        state=control.after_capture(runner,lambda _:resources,rank=0,graph_mode=True)
        self.assertEqual(runner.capture_model(),512)
        self.assertIs(state['group'],resources)

    def test_no_group_on_missing_capture(self):
        class Runner:
            cudagraph_manager=NS(needs_capture=lambda:False)
            def capture_model(self,*,profile_only=False):return 0
        runner=Runner()
        control.after_capture(runner,lambda _:self.fail('unexpected group'),rank=0)
        with self.assertRaisesRegex(RuntimeError,'actual decoder capture'):
            runner.capture_model()

    def test_controller_runs_stock_and_requires_two_group_markers(self):
        for complete in (True,False):
            with self.subTest(complete=complete),tempfile.TemporaryDirectory() as d:
                root=Path(d);dataset=root/'data.jsonl';dataset.write_text('{}\n')
                @contextlib.contextmanager
                def server(a,mode,log,*,stage_profile_dir,stage_profile_every,stage_profile_model_graph,stage_profile_nccl_group):
                    self.assertEqual(mode,'stock')
                    self.assertTrue(stage_profile_model_graph and stage_profile_nccl_group)
                    self.assertEqual(a.concurrency,[1,8,16,32])
                    for rank in (0,1):
                        row=dict(rank=rank,phase='C1',step=1,m=1,total_us=10,head_sample_us=2,model_other_us=8,
                                 inter_call_gap_us=0,stock_head_us=1,nested=True,model_graph_observed=True,model_graph_calls=1,
                                 model_graph_us=7,model_before_graph_us=1,model_outside_graph_after_us=0,
                                 model_graph_submit_cpu_us=2,model_execute_host_us=3,model_policy_cpu_us=0)
                        (stage_profile_dir/f'rank{rank}.jsonl').write_text(json.dumps(row)+'\n')
                    log.write_text(''.join(f'TP2 NCCL group control rank={rank} ready; Stock sampler only\n' for rank in range(2 if complete else 1)))
                    yield
                with patch.object(b,'server',server),patch.object(b,'run_client') as client,patch.object(b,'checkpoint_metadata',return_value={}),patch.object(b,'capture_command',return_value='fake'):
                    rc=bench.main(['--out',str(root/'out'),'--input-dataset',str(dataset),'--case','qwen4_35b_plain_tp2',
                                   '--nccl-group-only','--concurrency','1','8','16','32','--profile-concurrency','1','--min-samples','1'])
                    self.assertEqual(client.call_count,1);self.assertEqual(client.call_args.args[1],1)
                self.assertEqual(rc,0 if complete else 1)
                report=(root/'out/decode_stages.md').read_text()
                self.assertIn('nccl_group_only | 1/1 | 8.0 | 7.0',report)
                self.assertIn('extra group confirmed' if complete else 'not established',report)


    def test_graph_control_controller_verifies_equal_nonzero_graph_counts(self):
        for count in (34,0,33):
            with self.subTest(count=count),tempfile.TemporaryDirectory() as d:
                root=Path(d);dataset=root/'data.jsonl';dataset.write_text('{}\n')
                @contextlib.contextmanager
                def server(a,mode,log,*,stage_profile_dir,stage_profile_every,stage_profile_model_graph,stage_profile_nccl_graph):
                    self.assertEqual(mode,'stock')
                    self.assertTrue(stage_profile_model_graph and stage_profile_nccl_graph)
                    for rank in (0,1):
                        row=dict(rank=rank,phase='C1',step=1,m=1,total_us=10,head_sample_us=2,model_other_us=8,
                                 inter_call_gap_us=0,stock_head_us=1,nested=True,model_graph_observed=True,model_graph_calls=1,
                                 model_graph_us=7,model_before_graph_us=1,model_outside_graph_after_us=0,
                                 model_graph_submit_cpu_us=2,model_execute_host_us=3,model_policy_cpu_us=0)
                        (stage_profile_dir/f'rank{rank}.jsonl').write_text(json.dumps(row)+'\n')
                    log.write_text(f'TP2 NCCL graph control rank=0 ready graphs=34; Stock sampler only\nTP2 NCCL graph control rank=1 ready graphs={count}; Stock sampler only\n')
                    yield
                with patch.object(b,'server',server),patch.object(b,'run_client'),patch.object(b,'checkpoint_metadata',return_value={}),patch.object(b,'capture_command',return_value='fake'):
                    rc=bench.main(['--out',str(root/'out'),'--input-dataset',str(dataset),'--case','qwen4_35b_plain_tp2',
                                   '--nccl-graph-only','--concurrency','1','8','16','32','--profile-concurrency','1','--min-samples','1'])
                self.assertEqual(rc,0 if count==34 else 1)
                self.assertIn('extra graphs confirmed' if count==34 else 'not established',(root/'out/decode_stages.md').read_text())


if __name__=='__main__':unittest.main()
