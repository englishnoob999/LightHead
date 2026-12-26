import contextlib
from pathlib import Path
from types import SimpleNamespace as NS
import json
import tempfile
import threading
import unittest
from unittest.mock import patch
from . import decode_profile_hook as hook,decode_stage_benchmark as bench,server_benchmark as b


def schedule(new=False,computed=3,count=1,draft=False):
    return NS(finished_req_ids=[],scheduled_new_reqs=[NS(req_id='x',prompt_token_ids=[1,2,3])] if new else [],
              scheduled_cached_reqs=NS(req_ids=[] if new else ['x'],num_computed_tokens=[] if new else [computed]),
              num_scheduled_tokens={'x':count},scheduled_spec_decode_tokens={'x':[5]} if draft else {})


class FakeCuda:
    def __init__(self):self.clock=0;self.st=object();self.ready=True
    def current_stream(self,_):return self.st
    def is_current_stream_capturing(self):return False
    def Event(self,**kw):
        cuda=self
        class Event:
            def record(self,stream):self.time=cuda.clock
            def query(self):return cuda.ready
            def elapsed_time(self,other):return other.time-self.time
        return Event()


class DecodeStageTests(unittest.TestCase):
    def test_pure_decode_rejects_prefill_and_spec(self):
        p=hook.PureDecode()
        self.assertEqual(p.update(schedule(new=True,count=3)),0)
        self.assertEqual(p.update(schedule(computed=2)),0)
        self.assertEqual(p.update(schedule(count=2)),0)
        self.assertEqual(p.update(schedule(draft=True)),0)
        self.assertEqual(p.update(schedule()),1)

    def test_nested_and_split_spans(self):
        for nested in (True,False):
            with self.subTest(nested=nested),tempfile.TemporaryDirectory() as d:
                p=Path(d);(p/'phase.txt').write_text('C1')
                cuda=FakeCuda();trace=hook.Trace(NS(cuda=cuda),'gpu',p,0,every=1)
                trace.begin(schedule(new=True,count=3));trace.finish_execute()
                trace.begin(schedule());cuda.clock=5
                if not nested:trace.finish_execute();cuda.clock=6
                trace.begin_sample(NS(num_reqs=1,logits_indices=NS(numel=lambda:1),num_draft_tokens=0))
                trace.begin_head();cuda.clock+=1;trace.finish_head();cuda.clock+=1
                trace.finish_sample()
                if nested:cuda.clock+=1;trace.finish_execute()
                records=[json.loads(line) for line in (p/'rank0.jsonl').read_text().splitlines()]
                self.assertEqual(len(records),1)
                r=records[0]
                self.assertEqual(r['nested'],nested);self.assertEqual(r['head_sample_us'],2000)
                self.assertEqual(r['stock_head_us'],1000)
                self.assertEqual(r['inter_call_gap_us'],0 if nested else 1000)
                self.assertEqual(r['model_other_us'],6000 if nested else 5000)

    def test_model_graph_breakdown_excludes_sample_and_tracks_host(self):
        for nested in (True,False):
            with self.subTest(nested=nested),tempfile.TemporaryDirectory() as d:
                p=Path(d);(p/'phase.txt').write_text('C1')
                cuda=FakeCuda();trace=hook.Trace(NS(cuda=cuda),'gpu',p,0,every=1,model_graph=True)
                trace.graph_hook_ready=trace.policy_hook_ready=True
                trace.begin(schedule(new=True,count=3));trace.finish_execute()
                trace.begin(schedule());trace.in_execute=True;trace.thread=threading.get_ident()
                trace.frame['policy_calls']=1;trace.frame['policy_ns']=6500
                cuda.clock=1;mark=trace.graph_begin()
                cuda.clock=4;trace.graph_end(mark,2100)
                cuda.clock=5;mark=trace.graph_begin()
                cuda.clock=6;trace.graph_end(mark,3100)
                cuda.clock=7
                if not nested:
                    trace.frame['execute_host_ns']=100000
                    trace.in_execute=False;trace.finish_execute()
                trace.begin_sample(NS(num_reqs=1,logits_indices=NS(numel=lambda:1),num_draft_tokens=0))
                trace.in_sample=True
                self.assertIsNone(trace.graph_begin())
                cuda.clock=9;trace.frame['sample_host_ns']=30000
                trace.in_sample=False;trace.finish_sample()
                if nested:
                    cuda.clock=10;trace.frame['execute_host_ns']=130000
                    trace.in_execute=False;trace.finish_execute()
                row=json.loads((p/'rank0.jsonl').read_text())
                self.assertTrue(row['model_graph_observed'])
                self.assertEqual(row['model_graph_calls'],2)
                self.assertEqual(row['model_graph_us'],4000)
                self.assertEqual(row['model_before_graph_us'],1000)
                self.assertEqual(row['model_outside_graph_after_us'],3000 if nested else 2000)
                self.assertEqual(row['model_graph_submit_cpu_us'],5.2)
                self.assertEqual(row['model_execute_host_us'],100)
                self.assertEqual(row['model_policy_cpu_us'],6.5)
                row2=dict(row,model_graph_observed=False,model_graph_us=None)
                a=bench.aggregate([row,row2])[0]
                self.assertEqual(a['model_graph_samples'],1)
                self.assertEqual(a['model_graph_pct'],50)
                self.assertEqual(a['model_graph_us'],4000)

    def test_model_graph_other_stream_missing_not_zero(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'phase.txt').write_text('C1')
            cuda=FakeCuda();trace=hook.Trace(NS(cuda=cuda),'gpu',p,0,every=1,model_graph=True)
            trace.graph_hook_ready=True
            trace.begin(schedule(new=True,count=3));trace.finish_execute()
            trace.begin(schedule());trace.in_execute=True;trace.thread=threading.get_ident()
            saved=cuda.st;cuda.st=object()
            self.assertIsNone(trace.graph_begin())
            cuda.st=saved;cuda.clock=5
            trace.in_execute=False;trace.finish_execute()
            cuda.clock=6;trace.begin_sample(NS(num_reqs=1,logits_indices=NS(numel=lambda:1),num_draft_tokens=0))
            cuda.clock=7;trace.finish_sample()
            row=json.loads((p/'rank0.jsonl').read_text())
            self.assertFalse(row['model_graph_observed'])
            self.assertEqual(row['model_graph_missed'],1)
            self.assertIsNone(row['model_graph_us'])

    def test_graph_and_policy_hooks_only_active_model(self):
        from lighthead.sampling.policy import Policy
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'phase.txt').write_text('C1')
            cuda=FakeCuda()
            class Graph:
                def replay(self):cuda.clock+=2;return 42
            cuda.CUDAGraph=Graph
            t=NS(cuda=cuda);trace=hook.Trace(t,'gpu',p,0,every=1,model_graph=True)
            original=Policy.update
            try:
                hook.install_model_graph_hooks(trace,t)
                graph=Graph();self.assertEqual(graph.replay(),42)
                trace.begin(schedule(new=True,count=3));trace.finish_execute()
                trace.begin(schedule());trace.in_execute=True;trace.thread=threading.get_ident()
                pol=Policy(20,.95,.6);pol.update(schedule())
                self.assertEqual(graph.replay(),42)
                trace.in_sample=True;graph.replay();pol.update(schedule());trace.in_sample=False
                self.assertEqual(trace.frame['policy_calls'],1)
                self.assertEqual(len(trace.frame['graphs']),1)
            finally:Policy.update=original

    def test_unready_events_wait_without_synchronize(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'phase.txt').write_text('C1')
            cuda=FakeCuda();trace=hook.Trace(NS(cuda=cuda),'gpu',p,0,every=1)
            trace.begin(schedule(new=True,count=3));trace.finish_execute()
            trace.begin(schedule());cuda.clock=5
            trace.begin_sample(NS(num_reqs=1,logits_indices=NS(numel=lambda:1),num_draft_tokens=0))
            cuda.clock=6;trace.finish_sample()
            cuda.ready=False;cuda.clock=7;trace.finish_execute()
            self.assertEqual(len(trace.pending),1)
            self.assertFalse((p/'rank0.jsonl').read_text())
            cuda.ready=True;trace.poll()
            self.assertEqual(len(trace.pending),0)

    def test_rank_join_uses_one_critical_rank(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            def row(rank,step,total,sample):
                return dict(rank=rank,step=step,phase='C32',m=32,total_us=total,
                    head_sample_us=sample,model_other_us=total-sample,inter_call_gap_us=0,
                    stock_head_us=sample/2,nested=True)
            (p/'rank0.jsonl').write_text('\n'.join(map(json.dumps,[row(0,1,10,8),row(0,2,99,20)])))
            (p/'rank1.jsonl').write_text(json.dumps(row(1,1,20,4))+'\n')
            paired=bench.paired_rows(p)
            self.assertEqual(len(paired),1)
            self.assertEqual(paired[0]['critical_rank'],1)
            a=bench.aggregate(paired)[0]
            self.assertEqual(a['head_sample_pct'],20)
            self.assertAlmostEqual(a['theoretical_speedup_pct'],25)

    def test_qwen4_profile_case_preserves_matrix_settings(self):
        a=bench.parser().parse_args(['--case','qwen4_35b_plain_tp2'])
        c=next(c for c in bench.CASES if c.key==a.case[0])
        args=bench.case_args(a,c,Path('/tmp/qwen4_profile'))
        self.assertEqual((args.tp,args.dtype,args.base_bits,args.kv_cache_gib),(2,'bfloat16',7,4))
        self.assertTrue(args.tp2_device_fallback)
        self.assertFalse(args.tp2_serving_profile)
        self.assertFalse(args.mtp)
        a=bench.parser().parse_args(['--case','qwen4_35b_plain_tp2','--bf16-stock-precision'])
        args=bench.case_args(a,c,Path('/tmp/qwen4_profile'))
        k='LIGHTHEAD_EXPERIMENTAL_BF16_STOCK_PRECISION'
        self.assertEqual(b.server_env(args,'lighthead',base={})[k],'1')
        self.assertNotIn(k,b.server_env(args,'stock',base={k:'1'}))
        a=bench.parser().parse_args(['--case','qwen4_35b_plain_tp2','--bf16-stock-precision','--late-head-init'])
        args=bench.case_args(a,c,Path('/tmp/qwen4_profile'))
        self.assertTrue(args.tp2_late_head_init)
        k='LIGHTHEAD_EXPERIMENTAL_TP2_LATE_INIT'
        self.assertEqual(b.server_env(args,'lighthead',base={})[k],'1')
        self.assertNotIn(k,b.server_env(args,'stock',base={k:'1'}))


    def test_explicit_dense_lt_profile_is_lighthead_only(self):
        a=bench.parser().parse_args(['--case','qwen4_35b_plain_tp2','--bf16-stock-precision','--explicit-dense-lt'])
        c=next(c for c in bench.CASES if c.key==a.case[0])
        args=bench.case_args(a,c,Path('/tmp/qwen4_profile'))
        self.assertTrue(args.tp2_explicit_dense_lt)
        k='LIGHTHEAD_EXPERIMENTAL_TP2_EXPLICIT_DENSE_LT'
        self.assertEqual(b.server_env(args,'lighthead',base={})[k],'1')
        self.assertNotIn(k,b.server_env(args,'stock',base={k:'1'}))

    def test_dense_topk_triton_profile_is_lighthead_only(self):
        a=bench.parser().parse_args(['--case','qwen4_35b_plain_tp2','--bf16-stock-precision','--dense-topk-triton'])
        c=next(c for c in bench.CASES if c.key==a.case[0])
        args=bench.case_args(a,c,Path('/tmp/qwen4_profile'))
        self.assertTrue(args.tp2_dense_topk_triton)
        k='LIGHTHEAD_EXPERIMENTAL_TP2_DENSE_TOPK_TRITON'
        self.assertEqual(b.server_env(args,'lighthead',base={})[k],'1')
        self.assertNotIn(k,b.server_env(args,'stock',base={k:'1'}))

    def test_controller_uses_real_device_route_and_paired_settings(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);dataset=root/'data.jsonl';dataset.write_text('{}\n')
            calls=[]
            @contextlib.contextmanager
            def server(a,mode,log,*,stage_profile_dir,stage_profile_every):
                calls.append((a.model,mode,b.server_command(a)))
                self.assertTrue(a.tp2_device_fallback)
                self.assertFalse(a.tp2_serving_profile)
                self.assertFalse(a.tp2_serving_shadow)
                for rank in (0,1):
                    r=dict(rank=rank,step=10,phase='C1',m=1,total_us=10,head_sample_us=2,
                           model_other_us=8,inter_call_gap_us=0,stock_head_us=1 if mode=='stock' else None,nested=True)
                    (stage_profile_dir/f'rank{rank}.jsonl').write_text(json.dumps(r)+'\n')
                Path(log).write_text(('TP2 device fallback rank=0 ready M=[1] extra_allocated_bytes=100\n'
                                      'TP2 device fallback rank=1 ready M=[1] extra_allocated_bytes=100\n'
                                      'TP2 device fallback replay M=1 Q=1; no CPU decision readback steps=1/1 rows=1/1\n') if mode=='lighthead' else '')
                yield
            with patch.object(b,'server',server),patch.object(b,'run_client'),patch.object(b,'checkpoint_metadata',return_value={}),patch.object(b,'capture_command',return_value='fake'):
                result=bench.main(['--out',str(root/'out'),'--input-dataset',str(dataset),
                                  '--concurrency','1','--min-samples','1'])
            self.assertEqual(result,0);self.assertEqual(len(calls),4)
            self.assertEqual(calls[0][2],calls[1][2]);self.assertEqual(calls[2][2],calls[3][2])
            self.assertIn('20.0',(root/'out/decode_stages.md').read_text())

    def test_initialized_stock_keeps_capture_geometry_and_checks_all_ranks(self):
        for complete in (True,False):
            with self.subTest(complete=complete),tempfile.TemporaryDirectory() as d:
                root=Path(d);dataset=root/'data.jsonl';dataset.write_text('{}\n')
                @contextlib.contextmanager
                def server(a,mode,log,*,stage_profile_dir,stage_profile_every,stage_profile_model_graph,stage_profile_initialized_stock):
                    self.assertEqual(mode,'lighthead')
                    self.assertTrue(stage_profile_model_graph and stage_profile_initialized_stock)
                    self.assertEqual(a.concurrency,[1,8,16,32])
                    self.assertTrue(a.tp2_device_fallback and a.bf16_stock_precision)
                    for rank in (0,1):
                        r=dict(rank=rank,step=10,phase='C1',m=1,total_us=10,head_sample_us=2,
                               model_other_us=8,inter_call_gap_us=0,stock_head_us=1,nested=True,
                               model_graph_observed=True,model_graph_calls=1,model_graph_us=7,
                               model_before_graph_us=1,model_outside_graph_after_us=0,
                               model_graph_submit_cpu_us=2,model_execute_host_us=3,model_policy_cpu_us=1)
                        (stage_profile_dir/f'rank{rank}.jsonl').write_text(json.dumps(r)+'\n')
                    Path(log).write_text(''.join(f'TP2 initialized Stock rank={rank} ready M=[1, 32]; Native sampler only\n' for rank in range(2 if complete else 1)))
                    yield
                with patch.object(b,'server',server),patch.object(b,'run_client') as client,patch.object(b,'checkpoint_metadata',return_value={}),patch.object(b,'capture_command',return_value='fake'):
                    result=bench.main(['--out',str(root/'out'),'--input-dataset',str(dataset),
                                      '--case','qwen4_35b_plain_tp2','--bf16-stock-precision',
                                      '--initialized-stock-only','--concurrency','1','8','16','32',
                                      '--profile-concurrency','1','--min-samples','1'])
                    self.assertEqual(client.call_count,1)
                    self.assertEqual(client.call_args.args[1],1)
                self.assertEqual(result,0 if complete else 1)
                report=(root/'out/decode_stages.md').read_text()
                self.assertIn('initialized_stock | 1/1 | 8.0 | 7.0',report)
                self.assertIn('Native-only runtime confirmed' if complete else 'route not established',report)

    def test_released_stock_requires_release_witness_and_late_init(self):
        for complete in (True,False):
            with self.subTest(complete=complete),tempfile.TemporaryDirectory() as d:
                root=Path(d);dataset=root/'data.jsonl';dataset.write_text('{}\n')
                @contextlib.contextmanager
                def server(a,mode,log,*,stage_profile_dir,stage_profile_every,stage_profile_model_graph,stage_profile_initialized_stock,stage_profile_released_stock):
                    self.assertEqual(mode,'lighthead')
                    self.assertTrue(a.tp2_late_head_init and a.bf16_stock_precision)
                    self.assertTrue(stage_profile_model_graph and stage_profile_initialized_stock and stage_profile_released_stock)
                    lines=[]
                    for rank in (0,1):
                        row=dict(rank=rank,phase='C1',step=1,m=1,total_us=10,head_sample_us=2,model_other_us=8,
                                 inter_call_gap_us=0,stock_head_us=1,nested=True,model_graph_observed=True,model_graph_calls=1,
                                 model_graph_us=7,model_before_graph_us=1,model_outside_graph_after_us=0,
                                 model_graph_submit_cpu_us=2,model_execute_host_us=3,model_policy_cpu_us=0)
                        (stage_profile_dir/f'rank{rank}.jsonl').write_text(json.dumps(row)+'\n')
                        lines.extend([f'TP2 initialized Stock rank={rank} ready M=[1]; Native sampler only',
                                      f'TP2 late init rank={rank} ready M=[1]; extra_reserved_bytes=0; after model capture'])
                        if complete or rank==0:lines.append(f'TP2 released Stock rank={rank} ready M=[1]; released_allocated_bytes=1024')
                    log.write_text('\n'.join(lines))
                    yield
                with patch.object(b,'server',server),patch.object(b,'run_client'),patch.object(b,'checkpoint_metadata',return_value={}),patch.object(b,'capture_command',return_value='fake'):
                    rc=bench.main(['--out',str(root/'out'),'--input-dataset',str(dataset),'--case','qwen4_35b_plain_tp2',
                                   '--release-initialized-stock','--bf16-stock-precision','--concurrency','1','8','16','32',
                                   '--profile-concurrency','1','--min-samples','1'])
                self.assertEqual(rc,0 if complete else 1)
                self.assertIn('LH release and Native-only runtime confirmed' if complete else 'resource release not established',(root/'out/decode_stages.md').read_text())

    def test_startup_cut_runs_each_requested_phase_stock_only(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);dataset=root/'data.jsonl';dataset.write_text('{}\n');calls=[]
            @contextlib.contextmanager
            def server(a,mode,log,*,stage_profile_dir,stage_profile_every,stage_profile_model_graph,stage_profile_initialized_stock,stage_profile_startup_cut):
                self.assertEqual(mode,'lighthead');self.assertTrue(a.tp2_late_head_init and a.tp2_explicit_dense_lt)
                self.assertTrue(stage_profile_model_graph and stage_profile_initialized_stock)
                calls.append(stage_profile_startup_cut);lines=[]
                for rank in (0,1):
                    row=dict(rank=rank,phase='C1',step=1,m=1,total_us=10,head_sample_us=2,model_other_us=8,
                             inter_call_gap_us=0,stock_head_us=1,nested=True,model_graph_observed=True,model_graph_calls=1,
                             model_graph_us=7,model_before_graph_us=1,model_outside_graph_after_us=0,
                             model_graph_submit_cpu_us=2,model_execute_host_us=3,model_policy_cpu_us=0)
                    (stage_profile_dir/f'rank{rank}.jsonl').write_text(json.dumps(row)+'\n')
                    shapes='[]' if stage_profile_startup_cut=='metadata' else '[1]'
                    lines.extend([f'TP2 startup cut rank={rank} reached={stage_profile_startup_cut} M={shapes};',
                                  f'TP2 startup cut rank={rank} active={stage_profile_startup_cut}; Native sampler only'])
                    if stage_profile_startup_cut in ('single_replay_local','single_replay_no_if','single_replay_empty_if','single_replay_keep_tiled','single_replay_keep_dense','single_replay_keep_sampler','single_replay_keep_dense_gemm','single_replay_keep_dense_post','single_replay_keep_dense_no_topk','single_replay_side'):
                        lines.append(f'TP2 replay control rank={rank} M=1 stage={stage_profile_startup_cut}; local={stage_profile_startup_cut!="single_replay_side"}')
                    if stage_profile_startup_cut in ('single_replay_no_if','single_replay_empty_if','single_replay_keep_tiled','single_replay_keep_dense','single_replay_keep_sampler','single_replay_keep_dense_gemm','single_replay_keep_dense_post','single_replay_keep_dense_no_topk'):
                        cond_mode={'single_replay_no_if':'omit','single_replay_empty_if':'empty'}.get(stage_profile_startup_cut,stage_profile_startup_cut.removeprefix('single_replay_'))
                        lines.append(f'TP2 conditional control rank={rank} M=1 mode={cond_mode} predicates=3 all_false=True retained={int(cond_mode.startswith("keep_"))}')
                log.write_text('\n'.join(lines));yield
            with patch.object(b,'server',server),patch.object(b,'run_client'),patch.object(b,'checkpoint_metadata',return_value={}),patch.object(b,'capture_command',return_value='fake'):
                rc=bench.main(['--out',str(root/'out'),'--input-dataset',str(dataset),'--case','qwen4_35b_plain_tp2',
                               '--startup-cut','replayed','captured','warmup','single_replay','single_replay_local','single_replay_no_if','single_replay_empty_if','single_replay_keep_tiled','single_replay_keep_dense','single_replay_keep_sampler','single_replay_keep_dense_gemm','single_replay_keep_dense_post','single_replay_keep_dense_no_topk','single_replay_side','bypass_replayed','forced_replayed','--bf16-stock-precision','--explicit-dense-lt',
                               '--concurrency','1','8','16','32','--profile-concurrency','1','--min-samples','1'])
            self.assertEqual(rc,0);self.assertEqual(calls,['replayed','captured','warmup','single_replay','single_replay_local','single_replay_no_if','single_replay_empty_if','single_replay_keep_tiled','single_replay_keep_dense','single_replay_keep_sampler','single_replay_keep_dense_gemm','single_replay_keep_dense_post','single_replay_keep_dense_no_topk','single_replay_side','bypass_replayed','forced_replayed'])
            self.assertEqual((root/'out/decode_stages.md').read_text().count('startup phase and Native-only runtime confirmed'),16)


if __name__=='__main__':unittest.main()
