import unittest,tempfile,json
from pathlib import Path
from .compare import first_diff,compare_pair,read_trace,fixed_check

REQ=[dict(seed=100,prompt=[3,4]),dict(seed=101,prompt=[5,6])]
IDS=[[10,11],[12,13]]

def traces(path,ids=IDS,change=None):
    records=[]
    for j in range(2):
        rows=[dict(seed=r['seed'],pos=1+j,input=r['prompt'][-1] if j==0 else ids[i][j-1],hidden=f'h{i}-{j}',token=ids[i][j],sampled=1,rejected=0) for i,r in enumerate(REQ)]
        if change:change(j,rows)
        records.append(dict(step=j,m=2,hidden_shape=[2,4],hidden_dtype='torch.float16',rows=rows,optimized_attempt=0))
    path.write_text(''.join(json.dumps(z)+'\n' for z in records))
    return read_trace(path,REQ,ids)

class Tests(unittest.TestCase):
    def test_first_diff(self):
        self.assertIsNone(first_diff([1,2],[1,2]));self.assertEqual(first_diff([1,2],[1,3]),1);self.assertEqual(first_diff([1,2],[1]),1)
    def test_exact(self):
        s,d=compare_pair(IDS,IDS,REQ);self.assertEqual(s['exact'],2);self.assertEqual(s['matching_tokens'],4);self.assertFalse(d)
    def test_no_trace(self):
        s,d=compare_pair(IDS,[[10,9],[12,13]],REQ);self.assertEqual(s['untraced_or_length'],1);self.assertEqual(d[0]['first_diff'],1)
    def test_same_inputs(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'trace';a,c=traces(p);self.assertTrue(c['complete']);b,c=traces(p,[[10,9],[12,13]]);self.assertTrue(c['complete']);s,d=compare_pair(IDS,[[10,9],[12,13]],REQ,a,b);self.assertEqual(s['same_head_inputs_token_diff'],1);self.assertEqual(d[0]['first_diff'],1)
    def test_hidden_diff(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'trace';a,_=traces(p);b,_=traces(p,[[10,9],[12,13]],lambda j,r:r[0].update(hidden='new') if j==1 else None);s,d=compare_pair(IDS,[[10,9],[12,13]],REQ,a,b);self.assertEqual(s['hidden_diff'],1);self.assertEqual(d[0]['first_hidden_diff'],1)
    def test_batch_diff(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'trace';a,_=traces(p);b,_=traces(p,[[10,9],[12,13]],lambda j,r:r.reverse() if j==1 else None);s,d=compare_pair(IDS,[[10,9],[12,13]],REQ,a,b);self.assertEqual(s['batch_context_diff'],1)
    def test_other_row(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'trace';a,_=traces(p);b,_=traces(p,[[10,9],[12,13]],lambda j,r:r[1].update(hidden='different') if j==1 else None);s,d=compare_pair(IDS,[[10,9],[12,13]],REQ,a,b);self.assertEqual(s['other_rows_hidden_diff'],1)
    def test_coverage_and_fixed(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'trace';a,c=traces(p);self.assertTrue(fixed_check(a,REQ,IDS,2)['fixed_verified']);self.assertFalse(fixed_check(a,REQ,IDS,1)['fixed_verified']);self.assertEqual(c['observed'],4);self.assertEqual(c['api_token_bad'],0)
            z=p.read_text();p.write_text(z+z);_,c=read_trace(p,REQ,IDS);self.assertFalse(c['complete']);self.assertEqual(c['duplicate'],4)
    def test_trace_wrong_api(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'trace';traces(p);_,c=read_trace(p,REQ,[[10,9],[12,13]]);self.assertFalse(c['complete']);self.assertEqual(c['api_token_bad'],1)
    def test_local_shadow(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'trace';a,_=traces(p);z=[json.loads(line) for line in p.read_text().splitlines()]
            for rec in z:
                rec['optimized_attempt']=1;rec['shadow_checked']=True
                for r in rec['rows']:r['native_token']=r['token']
            p.write_text(''.join(json.dumps(r)+'\n' for r in z));b,c=read_trace(p,REQ,IDS)
            self.assertTrue(c['complete']);self.assertEqual(c['shadow_checked'],4);self.assertEqual(c['shadow_bad'],0)
            z[1]['rows'][0]['native_token']=99
            p.write_text(''.join(json.dumps(r)+'\n' for r in z));b,c=read_trace(p,REQ,IDS)
            self.assertFalse(c['complete']);self.assertEqual(c['shadow_bad'],1)
            z[1]['rows'][0].pop('native_token')
            p.write_text(''.join(json.dumps(r)+'\n' for r in z));b,c=read_trace(p,REQ,IDS)
            self.assertFalse(c['complete']);self.assertEqual(c['shadow_missing'],1)
    def test_wrong_input(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'trace';_,c=traces(p,change=lambda j,r:r[0].update(input=99) if j==1 else None)
            self.assertFalse(c['complete']);self.assertEqual(c['trace_input_bad'],1)
if __name__=='__main__':unittest.main()
