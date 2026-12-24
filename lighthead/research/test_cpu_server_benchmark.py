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
            '--input-dataset',str(p),'--concurrency','1','32','--repeats','3'])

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



if __name__=='__main__':unittest.main()
