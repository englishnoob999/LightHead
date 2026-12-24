"""CPU-only reporting tests; no claim of CUDA integration coverage."""
import json
import tempfile
import unittest
from pathlib import Path
from lighthead.utils.common import read, write
from lighthead.research.same_state import summarize, source_workloads, requests_for, main

class SameStateTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.tokens=[[10,11],[20,21,22,23]]
        self.a=dict(tp=2,concurrency=2,max_m=16,waves=1,seed=100,staggered=True,output_len=4,workload=str(self.root/'workload.json'))
        write(self.root/'workload.json',dict(prompts=[[1],[2],[3,4],[5,6]],seed=100))
        write(self.root/'config.json',dict(mode='speed',trace=True,shadow=True,settings=self.a))
        write(self.root/'tokens.json',self.tokens)
        self.z=dict(complete=True,diagnostic_only=True,mode='speed',profile=False,tokens=6,coverage={'1':dict(compact_fast=2),'2':dict(compact_fast=1)},compact_fast_tokens=4,attempted_tokens=4)
        write(self.root/'result.json',self.z)
        self.records=[]
        for j in range(4):
            rows=[]
            for i, ids in enumerate(self.tokens):
                if j>=len(ids):continue
                rows.append(dict(seed=102+i,pos=1+j,input=(4+2*i) if not j else ids[j-1],hidden='hash',token=ids[j],native_token=ids[j],sampled=1,rejected=0))
            self.records.append(dict(step=j+1,m=len(rows),shape=[len(rows),4096],dtype='torch.float16',rows=rows,shadow_requested=True,shadow_checked=True,shadow_input_equal=True,accounting_bad=0))
        self.save(0); self.save(1)
    def save(self,rank):
        (self.root/f'trace_rank{rank}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in self.records))
    def summary(self):return summarize(self.root,2,1)[0]
    def test_tp2_pass_counts_unique_positions(self):
        r=self.summary();self.assertEqual(r['status'],'PASS');self.assertEqual(r['matching_tokens'],6);self.assertEqual(r['exact_sequences'],2);self.assertTrue(r['same_input_verified'])
    def test_experimental_serving_requires_observed_early_exit(self):
        self.a.update(tp=1,verify_serving_optimizations=True)
        write(self.root/'config.json',dict(mode='speed',trace=True,shadow=True,settings=self.a))
        self.assertEqual(self.summary()['status'],'INCOMPLETE')
        self.z['serving_optimizations']=dict(dynamic_sampling=True,
            initial_token_certificate={'16':dict(early_exit=True,tile=256,proven=3,skipped_candidates=7)},
            direct_skip_compact_sampler_ms=[16],directed_seed_tile_requested={'16':4})
        write(self.root/'result.json',self.z)
        r=self.summary()
        self.assertEqual(r['status'],'PASS')
        self.assertEqual(r['early_proven_rows'],3)
        self.assertEqual(r['experimental_shapes'],'16')
        self.z['serving_optimizations']['initial_token_certificate']['16']['tile']=0
        write(self.root/'result.json',self.z)
        self.assertEqual(self.summary()['status'],'INCOMPLETE')
        self.z['serving_optimizations']['initial_token_certificate']['16'].update(tile=256,token_mismatch=1)
        write(self.root/'result.json',self.z)
        self.assertEqual(self.summary()['status'],'MISMATCH')
    def test_highm_requires_balance_execution_and_mid_proof(self):
        self.a.update(tp=1,verify_highm='both')
        write(self.root/'config.json',dict(mode='speed',trace=True,shadow=True,settings=self.a))
        cert=dict(early_exit=True,tile=256,proven=3,skipped_candidates=7,mid_proven=1,mid_skipped_candidates=5)
        self.z['serving_optimizations']=dict(dynamic_sampling=True,
            initial_token_certificate={'16':cert},refine_balance_ms=[16],refine_balance_last={'16':dict(jobs=0)})
        write(self.root/'result.json',self.z)
        self.assertEqual(self.summary()['status'],'INCOMPLETE')
        self.z['serving_optimizations']['refine_balance_last']['16']['jobs']=13
        write(self.root/'result.json',self.z)
        r=self.summary()
        self.assertEqual(r['status'],'PASS')
        self.assertEqual(r['mid_proven_rows'],1)
        self.assertEqual(r['balance_last_jobs'],13)
        cert['mid_token_mismatch']=1
        write(self.root/'result.json',self.z)
        self.assertEqual(self.summary()['status'],'MISMATCH')
        cert['mid_token_mismatch']=0
        cert['mid_proven']=0
        write(self.root/'result.json',self.z)
        self.assertEqual(self.summary()['status'],'INCOMPLETE')
    def test_native_mismatch(self):
        self.records[0]['rows'][0]['native_token']=999;self.save(1)
        r=self.summary();self.assertEqual(r['status'],'MISMATCH');self.assertEqual(r['mismatched_tokens'],1);self.assertEqual(r['rank_disagreements'],1)
    def test_both_ranks_mismatch(self):
        self.records[0]['rows'][0]['native_token']=999;self.save(0);self.save(1)
        r=self.summary();self.assertEqual(r['mismatched_tokens'],1);self.assertEqual(r['status'],'MISMATCH')
    def test_missing_input_equality_marker(self):
        self.records[0].pop('shadow_input_equal');self.save(1)
        r=self.summary();self.assertEqual(r['status'],'INCOMPLETE');self.assertFalse(r['same_input_verified'])
    def test_changed_hidden_or_context(self):
        rec=self.records[0];rec['shadow_input_equal']=False;rec['shadow_checked']=False
        for row in rec['rows']:row.pop('native_token')
        self.save(0);self.save(1)
        r=self.summary();self.assertEqual(r['status'],'INCOMPLETE');self.assertEqual(r['checked_tokens'],4)
    def test_missing_trace_row(self):
        self.records.pop();self.save(1);self.assertEqual(self.summary()['status'],'INCOMPLETE')
    def test_missing_fast_shape(self):
        self.z['coverage']['1']['compact_fast']=0;write(self.root/'result.json',self.z)
        r=self.summary();self.assertEqual(r['status'],'INCOMPLETE');self.assertEqual(r['missing_fast_ms'],'1')
    def fixed_split(self):
        # C=2, but the scheduler ran both fixed-length requests individually.
        self.a.update(staggered=False, output_len=2)
        write(self.root/'config.json',dict(mode='speed',trace=True,shadow=True,settings=self.a))
        self.tokens=[[10,11],[20,21]]
        write(self.root/'tokens.json',self.tokens)
        self.records=[]
        for i,ids in enumerate(self.tokens):
            for j,t in enumerate(ids):
                row=dict(seed=102+i,pos=1+j,input=(4+2*i) if not j else ids[j-1],
                         hidden='hash',token=t,native_token=t,sampled=1,rejected=0)
                self.records.append(dict(step=len(self.records)+1,m=1,shape=[1,4096],
                    dtype='torch.float16',rows=[row],shadow_requested=True,shadow_checked=True,
                    shadow_input_equal=True,accounting_bad=0))
        self.save(0);self.save(1)
        self.z.update(tokens=4,coverage={'1':dict(compact_fast=4,fast_rows=4),
            '2':dict(compact_fast=0,fast_rows=0)},compact_fast_tokens=4,attempted_tokens=4)
        write(self.root/'result.json',self.z)
    def test_fixed_split_uses_observed_m(self):
        self.fixed_split()
        r=self.summary();self.assertEqual(r['status'],'PASS');self.assertEqual(r['missing_fast_ms'],'')
        self.assertEqual(r['checked_tokens'],4);self.assertEqual(r['compact_fast_tokens'],4)
    def test_observed_shape_without_fast_rows_is_incomplete(self):
        self.fixed_split()
        self.z['coverage']['1']['fast_rows']=0
        write(self.root/'result.json',self.z)
        r=self.summary();self.assertEqual(r['status'],'INCOMPLETE');self.assertEqual(r['missing_fast_ms'],'1')
    def test_resummarize_existing_run(self):
        self.fixed_split()
        write(self.root/'manifest.json',dict(complete=True,diagnostic_only=True,
              verification='same_state_native',jobs=[dict(c=2,mode='speed',repeat=1,path='.',returncode=0)]))
        self.assertEqual(main(['--summarize-run',str(self.root)]),0)
        self.assertTrue(read(self.root/'accuracy.json')['passed'])
        self.assertIn('PASS',(self.root/'accuracy.csv').read_text())
        self.records[0]['rows'][0]['native_token']=999;self.save(1)
        self.assertEqual(main(['--summarize-run',str(self.root)]),2)
        self.assertFalse(read(self.root/'accuracy.json')['passed'])
    def test_resummarize_rejects_incomplete_manifest(self):
        write(self.root/'manifest.json',dict(complete=False,diagnostic_only=True,
              verification='same_state_native',jobs=[]))
        with self.assertRaises(ValueError):main(['--summarize-run',str(self.root)])
        self.assertFalse((self.root/'accuracy.csv').exists())
    def test_accounting_error(self):
        self.records[0]['accounting_bad']=1;self.save(0);self.assertEqual(self.summary()['status'],'MISMATCH')
    def test_api_error(self):
        self.records[0]['rows'][0]['token']=999;self.save(0);self.assertEqual(self.summary()['status'],'MISMATCH')
    def test_input_token_error(self):
        self.records[0]['rows'][0]['input']=999;self.save(0);self.assertEqual(self.summary()['status'],'MISMATCH')
    def test_duplicate(self):
        self.records.append(self.records[0]);self.save(0);self.assertEqual(self.summary()['status'],'INCOMPLETE')
    def test_length_validation(self):
        with self.assertRaises(ValueError):requests_for(self.a,[[1],[2]])
    def test_replay_source(self):
        write(self.root/'manifest.json',dict(complete=True,jobs=[dict(c=2,mode='stock',repeat=1,path='.')]))
        [(settings,bank)]=list(source_workloads(self.root,None));self.assertEqual(settings,self.a);self.assertEqual(bank,read(self.a['workload']))

if __name__=='__main__':unittest.main()
