import json,tempfile,unittest,random
from pathlib import Path
from .policy import options,check_choice,node_count,select,load_dispatch

class Test(unittest.TestCase):
    def test_options(self):
        caps=[64,96,128,192,256,384,512,768,1024,1536,2048,3072,4096]
        for m,active in [(1,[64,96,192,256]),(2,[64,96,128,192,256]),(4,[96,128,192,256]),(8,[192,256,384]),(16,[384,512,768])]:
            r=options(caps,active);self.assertEqual(r[0],dict(mode='dynamic_if',caps=active));self.assertEqual(r[1],dict(mode='shared_if',caps=active));self.assertTrue(all(check_choice(c,caps) for c in r));self.assertIn(dict(mode='fixed_capacity',caps=[active[-1]]),r)
    def test_invalid(self):
        for z in (dict(mode='shared_if',caps=[]),dict(mode='dynamic_if',caps=[99]),dict(mode='fixed_capacity',caps=[64,128]),dict(mode='shared_if',caps=[128,64]),dict(mode='switch',caps=[64])):
            with self.assertRaises(RuntimeError):check_choice(z,[64,128])
    def test_nodes(self):
        for k in range(2,14):
            c=list(range(k));self.assertEqual(node_count('dynamic_if',c)-node_count('shared_if',c),2*k)
        self.assertEqual(node_count('fixed_capacity',[64]),5)
    def test_select(self):
        self.assertEqual(select({0:100,1:99.5},.01),0);self.assertEqual(select({0:100,1:98,2:97},.01),2)
        with self.assertRaises(RuntimeError):select({1:100},.01)
    def test_load_plan(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'p.json';row=dict(choice=dict(mode='shared_if',caps=[64,96]),native=[64,96,128],audit_bad=0,forced_fallback_ok=True,holdout_batches=2)
            z=dict(schema=1,complete=True,source='captured_rows_regrouped',tuning_sha='a',asset_sha='b',settings={'k':20},shapes={'1':row})
            p.write_text(json.dumps(z));self.assertEqual(load_dispatch(p,'a','b',{'k':20},[1]),{'1':row['choice']})
            for field in ('audit_bad','forced_fallback_ok','holdout_batches'):
                bad=json.loads(json.dumps(z));del bad['shapes']['1'][field];p.write_text(json.dumps(bad))
                with self.assertRaises(RuntimeError):load_dispatch(p,'a','b',{'k':20},[1])
            p.write_text(json.dumps(z))
            with self.assertRaises(RuntimeError):load_dispatch(p,'changed','b',{'k':20},[1])
    def test_alias_stride_and_pad(self):
        import torch
        for m in (1,2,4,8,16):
            mx=256;flat=torch.empty(m*mx,dtype=torch.int32)
            for c in (256,64,96,192,64):
                flat.fill_(-123);view=flat[:m*c].view(m,c);self.assertTrue(view.is_contiguous());self.assertEqual(view.stride(),(c,1));self.assertEqual(flat.data_ptr(),view.data_ptr())
                target=torch.arange(m*c,dtype=torch.int32).view(m,c);view.copy_(target)
                out=torch.full((m,mx),151936,dtype=torch.int32);out[:,:c]=view
                self.assertTrue(torch.equal(out[:,:c],target));self.assertTrue(bool((out[:,c:]==151936).all()))
    def test_tie_padding_invariance(self):
        # Test the exact property used by the new branch: a finite equal-value
        # group has a split iff it contains both kept and dropped entries,
        # regardless of sort order; padding has invalid keys and -inf values.
        rng=random.Random(133)
        def split(rows):
            ordered=sorted(rows,key=lambda t:t[0]);return any(a[0]==b[0] and a[0]!=float('-inf') and a[1]!=b[1] for a,b in zip(ordered,ordered[1:]))
        for _ in range(1000):
            rows=[(rng.randrange(-5,6),bool(rng.randrange(2))) for _ in range(rng.randrange(1,100))]
            padded=rows+[(float('-inf'),False)]*rng.randrange(0,64);rng.shuffle(padded)
            self.assertEqual(split(rows),split(padded))
if __name__=='__main__':unittest.main()
