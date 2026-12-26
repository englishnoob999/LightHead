import tempfile
import unittest
from pathlib import Path
from . import final_audit as f, server_benchmark as b, serving_eval as se
from lighthead.utils.common import read, write, sha


class FinalAuditTests(unittest.TestCase):
    def args(self, p):
        a=f.parser().parse_args(['--platform','L40S','--out',str(p/'out'),'--timed-root',str(p/'timed'),
                                 '--input-dataset',str(p/'dataset.jsonl')])
        a.input_dataset.write_text('{}\n')
        return a

    def test_six_untimed_jobs(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(Path(d))
            jobs=list(f.jobs(a))
            self.assertEqual(len(jobs),6)
            for key,kind,cmd,gpu in jobs:
                if gpu is not None:
                    args=se.parser(False,same_state=True).parse_args(cmd[2:])
                    self.assertTrue(args.verify_dynamic_sampling)
                    self.assertEqual(args.batch_sizes,[16,32])
                else:
                    args=b.parser().parse_args(cmd[2:]);b.validate(args)
                    self.assertFalse(args.reuse_stock)
                    self.assertTrue(args.coverage_audit or args.spec_shadow or args.tp2_serving_shadow)
                    if args.tp==2:
                        self.assertTrue(args.tp2_spec_device_fallback if args.draft_model else args.tp2_device_fallback)
                    self.assertEqual((args.temperature,args.top_k,args.top_p),(.6,20,.95))

    def test_summary_distinguishes_missing_and_failed(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(Path(d));a.out.mkdir()
            key='qwen35_9b_plain_tp1'
            p=a.out/key/'shadow';p.mkdir(parents=True)
            write(p/'accuracy.json',dict(passed=True,rows=[dict(checked_tokens=20,mismatched_tokens=0,
                attempted_tokens=20,compact_fast_tokens=19)]))
            status=[dict(case=key,kind='shadow',returncode=0)]
            output=f.summarize(a,status)
            self.assertEqual(output[0]['status'],'PASS')
            self.assertEqual(output[1]['status'],'PENDING')
            self.assertIn('95.00%',(a.out/'final_audit.md').read_text())
            status[0]['returncode']=1
            self.assertEqual(f.summarize(a,status)[0]['status'],'FAIL')
            self.assertTrue(any(r['scope']=='natural_source_unavailable' for r in read(a.out/'final_audit.json')['coverage']))

    def test_natural_spec_reuses_only_matching_settings(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(Path(d));case=f.reg.CASES[3]
            p=a.timed_root/case.key;p.mkdir(parents=True)
            settings=dict(model=case.model,tp=2,dtype='half',draft_model=case.draft,base_bits=5,
                          temperature=.6,top_k=20,top_p=.95,spec_sparse_union=True,
                          tp2_spec_device_fallback=True,tp2_spec_global_cutoff=True,
                          tp2_spec_draft=True,tp2_spec_draft_mode='native')
            man=dict(complete=True,settings=settings,dataset_sha256=sha(a.input_dataset),git_revision='prior')
            write(p/'manifest.json',man)
            write(a.timed_root/'route_coverage.json',[dict(case=case.key,scope='sampled_device_graph_rows')])
            self.assertEqual(f.natural_spec(a,case.key)[0]['source_revision'],'prior')
            settings['tp2_spec_device_fallback']=False
            write(p/'manifest.json',man)
            with self.assertRaises(ValueError):f.natural_spec(a,case.key)
