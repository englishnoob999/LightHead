"""CPU-only matrix controller tests: command coverage, failed-case resume."""
import csv
from pathlib import Path
import socket
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from lighthead.research import server_matrix as m, server_benchmark as b
from lighthead.utils.common import read, write, csvwrite


class ServerMatrixTests(unittest.TestCase):
    def args(self,d):
        root=Path(d);dataset=root/"spec_bench.jsonl";dataset.write_text("{}\n")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0));port=sock.getsockname()[1]
        return m.parser().parse_args(["--out",str(root/"runs"),"--input-dataset",str(dataset),
                                      "--port",str(port),"--platform","L40S","--concurrency","1","8","16","32","--num-prompts-c1","128"])

    def test_auto_platform_resolves_selected_devices_once(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d);a.final_qwen=True;a.tp1_only=True;a.devices="0";a.platform="auto"
            with patch.object(m,"detect_gpu_names",return_value=["GB10"]) as detect:
                m.validate(a)
                self.assertEqual(m.settings(a)["platform"],"GB10")
                for case in m.cases(a):
                    child=b.parser().parse_args(m.command(a,case,Path(d)/"out")[2:])
                    self.assertEqual(child.platform,"GB10")
                detect.assert_called_once_with(["0"])
            a=self.args(d);a.final_qwen=True;a.platform="auto"
            with patch.object(m,"detect_gpu_names",return_value=["L40S","RTX PRO 6000"]) as detect:
                m.validate(a)
                st=m.settings(a)
                self.assertEqual(st["platform"],"L40S + RTX PRO 6000")
                for case in m.cases(a):
                    self.assertEqual(st["platform_by_case"][case.key],
                                     "L40S" if case.tp==1 else "L40S + RTX PRO 6000")
                detect.assert_called_once_with(["0","1"])
            a=self.args(d);a.platform="manual"
            with patch.object(m,"detect_gpu_names") as detect:
                m.validate(a);self.assertEqual(m.settings(a)["platform"],"manual")
                detect.assert_not_called()

    def test_single_gpu_spark_and_platform_provenance(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d);a.final_qwen=True
            baseline=m.cases(a)
            a.devices="0";a.platform="GB10"
            with self.assertRaisesRegex(ValueError,"TP=2.*supplies 1 GPU"):m.validate(a)
            a.tp1_only=True
            m.validate(a)
            selected=m.cases(a)
            self.assertEqual(selected,[c for c in baseline if c.tp==1])
            self.assertEqual(len(selected),10)
            for case in selected:
                for stock_only in (False,True):
                    cmd=m.command(a,case,Path(d)/"out",stock_only=stock_only)
                    args=b.parser().parse_args(cmd[2:])
                    b.validate(args)
                    self.assertEqual((args.tp,args.devices,args.platform),(1,"0","GB10"))
                    self.assertEqual((args.kv_cache_gib,args.gpu_memory_utilization),(case.kv_gib,case.utilization))
            self.assertEqual(m.settings(a)["platform"],"GB10")
            a.matrix_case=["qwen35_4b_plain_tp1"];a.tp1_only=False
            m.validate(a)  # explicit TP1 selection does not require a second GPU
            a.matrix_case=["qwen35_4b_plain_tp2"];a.tp1_only=True
            with self.assertRaisesRegex(ValueError,"tp1-only"):m.validate(a)
            a.tp1_only=False;a.matrix_case=None;a.devices="0,1,2"
            m.validate(a)  # unused GPUs are permitted
            a.devices="0,0"
            with self.assertRaisesRegex(ValueError,"distinct"):m.validate(a)

    def test_memory_budget_overrides_do_not_change_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d);original=m.cases(a)
            a.kv_cache_gib=12.5;a.gpu_memory_utilization=.75
            m.validate(a)
            for case in m.cases(a):
                args=b.parser().parse_args(m.command(a,case,Path(d)/"run")[2:])
                self.assertEqual((args.kv_cache_gib,args.gpu_memory_utilization),(12.5,.75))
            self.assertNotEqual(m.cases(a),original)
            a.kv_cache_gib=None;a.gpu_memory_utilization=None
            self.assertEqual(m.cases(a),original)
            a.kv_cache_gib=float('inf')
            with self.assertRaisesRegex(ValueError,"memory budget"):m.validate(a)

    def test_resume_legacy_platform_inference_and_device_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d);a.tp1_only=True;a.platform="GB10";a.devices="0"
            new=m.settings(a);old=dict(new);old.pop("platform");old["devices"]="0,1"
            trace={"x":{"attempts":[{"command":["python","bench.py","--platform","GB10"]}]}}
            self.assertEqual(m.resume_settings(old,new,trace),new)
            self.assertNotEqual(m.resume_settings(old,new,{}),new)
            trace["x"]["attempts"].append({"command":["python","bench.py","--platform","L40S"]})
            with self.assertRaisesRegex(ValueError,"conflicting platform"):m.resume_settings(old,new,trace)
            a.platform="L40S";new=m.settings(a)
            self.assertEqual(m.resume_settings(old,new,{}),new)
            old["devices"]="1,0"
            self.assertNotEqual(m.resume_settings(old,new,{}),new)

    def test_default_c1_and_legacy_resume_counts(self):
        self.assertEqual(m.parser().parse_args([]).num_prompts_c1,16)
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d)
            old=m.settings(a)
            self.assertNotIn("num_prompts_c1",old)
            a.num_prompts_c1=16
            new=m.settings(a)
            self.assertNotEqual(m.resume_settings(old,new,{}),new)
            self.assertFalse(m.same_c1_count(old,a))
            a.num_prompts_c1=128
            legacy=dict(old,num_prompts_c1=128)
            self.assertEqual(m.resume_settings(legacy,m.settings(a),{}),m.settings(a))
            self.assertTrue(m.same_c1_count(old,a))

    def test_short_c1_flag_is_part_of_matrix_workload(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d);case=m.cases(a)[0]
            original=m.settings(a)
            self.assertNotIn('num_prompts_c1',original)
            a.num_prompts_c1=16
            m.validate(a)
            self.assertEqual(m.settings(a)['num_prompts_c1'],16)
            for stock_only in (False,True):
                parsed=b.parser().parse_args(m.command(a,case,Path(d)/'out',stock_only=stock_only)[2:])
                self.assertEqual(b.prompt_count(parsed,1),16)
                self.assertEqual(b.prompt_count(parsed,8),128)
            a.num_prompts_c1=0
            with self.assertRaises(ValueError):m.validate(a)

    def test_all_eight_pairs(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d)
            cs=m.cases()
            self.assertEqual(len(cs),8)
            self.assertEqual(len({c.key for c in cs}),8)
            self.assertEqual({(c.tp,bool(c.draft)) for c in cs if c.model==m.QWEN35},
                             {(1,False),(2,False),(1,True),(2,True)})
            for model in (m.QWEN36,m.GEMMA):
                self.assertEqual({(c.tp,bool(c.draft)) for c in cs if c.model==model},{(1,False),(2,False)})
            for c in cs:
                args=b.parser().parse_args(m.command(a,c,Path(d)/c.key)[2:])
                b.validate(args)
                self.assertEqual(args.devices,"0" if c.tp==1 else "0,1")
                self.assertEqual(args.draft_model,c.draft)
                self.assertEqual(b.tp2_draft_requested(args),c.tp==2 and bool(c.draft))
                if c.tp==2 and c.draft:
                    self.assertEqual(b.server_env(args,"lighthead",base={})["LIGHTHEAD_TP2_SPEC_DRAFT_MODE"],"native")
                self.assertTrue(args.spec_sparse_union)
                self.assertFalse(args.fused_restore)
                self.assertFalse(args.spec_shadow)
                self.assertFalse(args.spec_timing)
                self.assertTrue(args.allow_witness_failure)
                self.assertEqual(args.client_timeout,1800)
                self.assertEqual(args.repeats,1)

    def test_extended_final_matrix_and_filter(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d);a.include_gemma_e4b=True;a.qwen36_draft=Path(d)/"converted"
            cs=m.cases(a)
            self.assertEqual(len(cs),12)
            self.assertEqual(len({c.key for c in cs}),12)
            self.assertEqual({(c.tp,bool(c.draft)) for c in cs if c.model==m.QWEN36},
                             {(1,False),(2,False),(1,True),(2,True)})
            e4b=[c for c in cs if c.model==m.GEMMA_E4B]
            self.assertEqual({(c.tp,c.dtype,c.bits,c.kv_gib) for c in e4b},
                             {(1,"bfloat16",7,4),(2,"bfloat16",7,4)})
            for c in cs:
                args=b.parser().parse_args(m.command(a,c,Path(d)/c.key)[2:])
                b.validate(args)
                if c.model==m.QWEN36 and c.draft:
                    self.assertEqual(args.draft_model,str(a.qwen36_draft.resolve()))
            a.matrix_case=[c.key for c in e4b]
            self.assertEqual(m.cases(a),e4b)
            a.include_gemma_e4b=False
            with self.assertRaises(ValueError):m.validate(a)

    def test_modern_matrix_audits_before_timing(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d);a.modern_qwen=True
            cs=m.cases(a);self.assertEqual(len(cs),8)
            self.assertEqual(sum(c.mtp for c in cs),4)
            for c in cs:
                cmd=m.command(a,c,Path(d)/c.key)
                if c.mtp_stock_only:cmd+=['--stock-only']
                args=b.parser().parse_args(cmd[2:])
                b.validate(args)
                self.assertEqual(args.mtp,c.mtp)
                if c.model==m.QWEN4:
                    self.assertEqual((args.dtype,args.base_bits),('bfloat16',7))
                    if c.mtp:
                        self.assertFalse(c.mtp_stock_only)
                        self.assertFalse(args.stock_only)
                        self.assertEqual(b.device_requested(args,speculative=True),c.tp==2)
                        self.assertEqual(b.server_env(args,'lighthead',base={})['LIGHTHEAD_SPEC_DRAFT'],'0')
                if c.mtp:self.assertEqual(args.mtp_index_share,c.mtp_index_share)
            a.matrix_case=['qwen38_27b_mtp_tp1'];calls=[];passing=False
            def fake(cmd,**kwargs):
                args=b.parser().parse_args(cmd[2:]);out=args.out;out.mkdir();calls.append((args.spec_shadow,args.stock_only,bool(args.reuse_stock)))
                if args.spec_shadow:
                    write(out/'shadow_accuracy.json',dict(passed=passing))
                    return SimpleNamespace(returncode=0 if passing else 1)
                write(out/'manifest.json',dict(complete=True,speculative_evidence={'target_replay':True},
                    settings={k:getattr(args,k) for k in ('model','tp','dtype','draft_model','mtp','concurrency','repeats','stock_only')}))
                csvwrite(out/'summary.csv',[dict(model=args.model,tp=args.tp,c=c,decoding='mtp',
                    stock_repeats=args.repeats,lighthead_repeats=0 if args.stock_only else args.repeats,stock_tok_s=100,lighthead_tok_s=None if args.stock_only else 110,
                    stock_sampler='native_triton_top_k_top_p',acceleration_status='stock_only' if args.stock_only else 'target_replay_only') for c in args.concurrency])
                return SimpleNamespace(returncode=0)
            with patch.object(m.shutil,'which',return_value='/fake/vllm'):
                self.assertEqual(m.execute(a,runner=fake),1)
                self.assertEqual(calls,[(False,True,False),(True,False,False)])
                self.assertIn('100.00 → —',(a.out/'matrix_summary.md').read_text())
                # Throughput-only resume keeps prior failed audit and Stock.
                a.skip_mtp_shadow=True;calls.clear()
                self.assertEqual(m.execute(a,runner=fake),0)
                self.assertEqual(calls,[(False,False,True)])
                report=(a.out/'matrix_summary.md').read_text()
                self.assertIn("audit skipped_prior_failure; throughput only",report)
                with (a.out/'matrix_summary.csv').open() as f:
                    self.assertEqual({r['same_state_audit'] for r in csv.DictReader(f)},{"skipped_prior_failure"})
                calls.clear()
                self.assertEqual(m.execute(a,runner=fake),0)
                self.assertEqual(calls,[])
                # Strict resume must not accept the throughput-only pair.
                a.skip_mtp_shadow=False
                passing=True;calls.clear()
                self.assertEqual(m.execute(a,runner=fake),0)
                self.assertEqual(calls,[(True,False,False),(False,False,True)])
                calls.clear()
                self.assertEqual(m.execute(a,runner=fake),0)
                self.assertEqual(calls,[])

    def test_qwen4_bf16_mtp_resume_stock_only(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d);a.modern_qwen=True;a.matrix_case=['qwen4_35b_mtp_tp1','qwen4_35b_mtp_tp2']
            calls=[]
            def fake(cmd,**kwargs):
                args=b.parser().parse_args(cmd[2:]);b.validate(args)
                calls.append((args.tp,args.stock_only,args.spec_shadow,bool(args.reuse_stock)))
                self.assertEqual((args.dtype,args.base_bits),('bfloat16',7))
                out=args.out;out.mkdir()
                write(out/'manifest.json',dict(complete=True,speculative_evidence={'target_replay':not args.stock_only},
                    settings={k:getattr(args,k) for k in ('model','tp','dtype','draft_model','mtp','concurrency','repeats','stock_only')}))
                csvwrite(out/'summary.csv',[dict(model=args.model,tp=args.tp,c=c,decoding='mtp',
                    stock_repeats=args.repeats,lighthead_repeats=0 if args.stock_only else args.repeats,
                    stock_tok_s=100,lighthead_tok_s=None if args.stock_only else 110,
                    stock_sampler='native_triton_top_k_top_p',acceleration_status='stock_only' if args.stock_only else 'target_replay_only') for c in args.concurrency])
                return SimpleNamespace(returncode=0)
            with patch.object(m.shutil,'which',return_value='/fake/vllm'):
                # Simulate a manifest saved by the old Stock-only controller.
                with patch.object(m.Case,'mtp_stock_only',property(lambda self:self.mtp and self.dtype!='half')):
                    self.assertEqual(m.execute(a,runner=fake),1)
                    self.assertEqual(calls,[(1,True,False,False),(2,True,False,False)])
                    self.assertTrue(all(e['status']=='stock_only_unsupported' for e in read(a.out/'matrix_manifest.json')['results'].values()))
                calls.clear();a.skip_mtp_shadow=True
                self.assertEqual(m.execute(a,runner=fake),0)
                self.assertEqual(calls,[(1,False,False,True),(2,False,False,True)])
                self.assertIn('audit skipped; throughput only',(a.out/'matrix_summary.md').read_text())
                self.assertTrue(read(a.out/'matrix_manifest.json')['complete'])
                calls.clear()
                self.assertEqual(m.execute(a,runner=fake),0)
                self.assertEqual(calls,[])

    def test_final_qwen_commands_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d);a.final_qwen=True;a.skip_mtp_shadow=True
            cs=m.cases(a)
            self.assertEqual(len(cs),20)
            self.assertEqual(len({c.key for c in cs}),20)
            for model in {c.model for c in cs}:
                self.assertEqual({(c.tp,c.decoding=="plain") for c in cs if c.model==model},
                                 {(1,True),(1,False),(2,True),(2,False)})
            for c in cs:
                for stock in (True,False):
                    args=b.parser().parse_args(m.command(a,c,Path(d)/c.key,stock_only=stock)[2:])
                    b.validate(args)
                    self.assertEqual(args.stock_only,stock)
                    self.assertEqual(args.tp1_radix_cutoff,not stock and c.tp==1 and c.decoding=="plain" and c.dtype=="half")
                    self.assertEqual(args.tp2_dense_topk_triton,not stock and c.tp==2 and c.decoding=="plain")
                    self.assertEqual(args.tp2_explicit_dense_lt,not stock and c.tp==2 and c.decoding=="plain" and c.dtype=="bfloat16")
                    self.assertEqual(b.server_env(args,"stock",base={}),
                        b.server_env(b.parser().parse_args(m.command(a,c,Path(d)/c.key,stock_only=not stock)[2:]),"stock",base={}))
            # Fail after Stock completed, then simulate crash after second Stock
            # completed but before the controller processed the result.
            a.matrix_case=['qwen35_4b_plain_tp1','qwen35_9b_plain_tp2']
            calls=[];fail=True;interrupt=True
            def fake(cmd,**kwargs):
                args=b.parser().parse_args(cmd[2:]);b.validate(args)
                out=args.out;out.mkdir()
                key=out.parent.name;calls.append((key,args.stock_only,bool(args.reuse_stock)))
                if fail and not args.stock_only:
                    return SimpleNamespace(returncode=1)
                st={k:getattr(args,k) for k in ('model','tp','dtype','draft_model','mtp','concurrency','repeats','stock_only')}
                write(out/'manifest.json',dict(complete=True,git_revision='revision',
                    lighthead_qualified_shapes=[1],device_fallback_evidence={'replay':True},settings=st))
                csvwrite(out/'summary.csv',[dict(model=args.model,tp=args.tp,c=c,decoding='plain',
                    stock_repeats=args.repeats,lighthead_repeats=0 if args.stock_only else args.repeats,
                    stock_tok_s=100,lighthead_tok_s=None if args.stock_only else 110,
                    stock_sampler='native_triton_top_k_top_p',acceleration_status='stock_only' if args.stock_only else 'qualified') for c in args.concurrency])
                if interrupt and key=='qwen35_9b_plain_tp2' and args.stock_only:raise KeyboardInterrupt()
                return SimpleNamespace(returncode=0)
            with patch.object(m.shutil,'which',return_value='/fake/vllm'):
                with self.assertRaises(KeyboardInterrupt):m.execute(a,runner=fake)
                self.assertEqual(len(calls),3)
                fail=False;interrupt=False;calls.clear()
                self.assertEqual(m.execute(a,runner=fake),0)
                self.assertEqual(calls,[('qwen35_4b_plain_tp1',False,True),('qwen35_9b_plain_tp2',False,True)])
                calls.clear()
                self.assertEqual(m.execute(a,runner=fake),0)
                self.assertEqual(calls,[])

    def test_continue_resume_and_summary(self):
        with tempfile.TemporaryDirectory() as d:
            a=self.args(d)
            seen=[]
            fail={m.cases()[1].key}
            def fake(cmd,**kwargs):
                args=b.parser().parse_args(cmd[2:])
                out=args.out;key=out.parent.name;seen.append(key)
                self.assertFalse(out.exists())
                out.mkdir()
                if key in fail:
                    write(out/"manifest.json",dict(complete=False))
                    return SimpleNamespace(returncode=1)
                manifest=dict(complete=True,git_revision="fake",
                              settings={k:getattr(args,k) for k in ("model","tp","dtype","draft_model","concurrency","repeats")})
                write(out/"manifest.json",manifest)
                csvwrite(out/"summary.csv",[dict(model=args.model,tp=args.tp,c=c,decoding="eagle3" if args.draft_model else "plain",
                    stock_repeats=args.repeats,lighthead_repeats=args.repeats,stock_tok_s=100,lighthead_tok_s=110,
                    stock_sampler="native_triton_top_k_top_p",acceleration_status="target_replay_only" if args.draft_model and args.tp==2 else
                    "target_and_draft_replay" if args.draft_model else "qualified") for c in args.concurrency])
                return SimpleNamespace(returncode=0)
            with patch.object(m.shutil,"which",return_value="/fake/vllm"):
                self.assertEqual(m.execute(a,runner=fake),1)
                self.assertEqual(len(seen),8)
                manifest=read(a.out/"matrix_manifest.json")
                self.assertFalse(manifest["complete"])
                self.assertEqual(manifest["results"][m.cases()[1].key]["status"],"failed")
                with (a.out/"matrix_summary.csv").open() as f:self.assertEqual(len(list(csv.DictReader(f))),28)
                self.assertIn("failed",(a.out/"matrix_summary.md").read_text())
                fail.clear();seen.clear()
                self.assertEqual(m.execute(a,runner=fake),0)
                self.assertEqual(seen,[m.cases()[1].key])
                manifest=read(a.out/"matrix_manifest.json")
                self.assertTrue(manifest["complete"])
                self.assertEqual(len(manifest["results"][m.cases()[1].key]["attempts"]),2)
                with (a.out/"matrix_summary.csv").open() as f:self.assertEqual(len(list(csv.DictReader(f))),32)
                seen.clear()
                self.assertEqual(m.execute(a,runner=fake),0)
                self.assertEqual(seen,[])
                a.repeats=2
                with self.assertRaises(ValueError):m.execute(a,runner=fake)


if __name__=="__main__":unittest.main()
