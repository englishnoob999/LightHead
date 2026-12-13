"""CPU-only reporting tests; no claim of CUDA integration coverage."""
import json
import tempfile
import unittest
from pathlib import Path
from lighthead.utils.common import read, write
from lighthead.research.same_state import summarize, source_workloads, requests_for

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
