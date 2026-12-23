"""Independent policy tests and a CUDA smoke test for the draft shortcut."""
import itertools
import unittest
from lighthead.integration.vllm.greedy_policy import speculative_greedy_mode, speculative_seed_mode, speculative_draft_seed_count


def proof_reference(intervals):
    """Lexicographic lower-bound winner, or None when any rival could win."""
    best=min(intervals,key=lambda z:(-z[1],z[0]))
    token,lo,_=best
    return token if all(i==token or hi<lo or (hi==lo and i>token)
                       for i,_,hi in intervals) else None


class GreedyPolicyTest(unittest.TestCase):
    def test_performance_defaults(self):
        self.assertEqual(speculative_greedy_mode('target',compatible=True,fp16=True,mapped_draft=False,env={}), 'direct')
        self.assertEqual(speculative_greedy_mode('draft',compatible=True,fp16=True,mapped_draft=True,env={}), 'direct')
        self.assertEqual(speculative_seed_mode('draft',direct=True,env={}), 'rowwise')
        self.assertEqual(speculative_greedy_mode('target',compatible=True,fp16=True,mapped_draft=False,rows=1,env={}), 'native')
        self.assertEqual(speculative_greedy_mode('target',compatible=True,fp16=True,mapped_draft=False,rows=1,env={'LIGHTHEAD_SPEC_TARGET_MODE':'direct'}), 'direct')

    def test_keep_legacy(self):
        for kw in (dict(compatible=False,fp16=True,mapped_draft=True),
                   dict(compatible=True,fp16=False,mapped_draft=True),
                   dict(compatible=True,fp16=True,mapped_draft=False)):
            self.assertEqual(speculative_greedy_mode('draft',env={},**kw),'native')
        self.assertEqual(speculative_greedy_mode('draft',compatible=True,fp16=True,mapped_draft=True,
                         env={'LIGHTHEAD_SPEC_DRAFT_MODE':'native'}),'native')
        self.assertEqual(speculative_seed_mode('target',direct=True,env={}), 'native')

    def test_draft_seed_count(self):
        self.assertEqual(speculative_draft_seed_count(32,direct=True,env={}),8)
        self.assertEqual(speculative_draft_seed_count(4,direct=True,env={}),4)
        self.assertEqual(speculative_draft_seed_count(32,direct=False,env={}),32)
        self.assertEqual(speculative_draft_seed_count(32,direct=True,env={'LIGHTHEAD_SPEC_DRAFT_SEED_COUNT':'16'}),16)
        with self.assertRaises(ValueError):
            speculative_draft_seed_count(32,direct=True,env={'LIGHTHEAD_SPEC_DRAFT_SEED_COUNT':'0'})

    def test_invalid_setting(self):
        with self.assertRaises(ValueError):
            speculative_greedy_mode('draft',compatible=True,fp16=True,mapped_draft=True,
                                    env={'LIGHTHEAD_SPEC_DRAFT_MODE':'bad'})
        with self.assertRaises(ValueError):
            speculative_seed_mode('draft',direct=True,env={'LIGHTHEAD_SPEC_DRAFT_SEED':'bad'})

    def test_proof_sound_exhaustively(self):
        cells=[(a,b) for a in range(-1,3) for b in range(a,3)]
        # Mapped IDs deliberately do not follow draft-vocabulary order.
        for bounds in itertools.product(cells,repeat=3):
            intervals=[(i,*v) for i,v in zip((12,3,7),bounds)]
            certified=proof_reference(intervals)
            if certified is not None:
                for values in itertools.product(*(range(a,b+1) for a,b in bounds)):
                    expected=min(zip((12,3,7),values),key=lambda z:(-z[1],z[0]))[0]
                    self.assertEqual(certified,expected)


try:
    import torch
    CUDA=torch.cuda.is_available()
except ImportError:
    CUDA=False


@unittest.skipUnless(CUDA,'requires CUDA and Triton')
class DraftKernelTest(unittest.TestCase):
    def test_draft_certificate_mapped_ties_and_ambiguity(self):
        from types import SimpleNamespace
        from lighthead.native.lt_backend.draft_argmax import certify_draft_intervals
        def t(x,dtype):
            return torch.tensor(x,device='cuda',dtype=dtype)
        # seed 0 maps to target ID 20, seed 1 to 5; terminal 2 maps to 9.
        target=t([20,5,9,13],torch.int32)
        p=SimpleNamespace(m=4,n=4,seed_count=2,capmax=4,draft_targets=target,
                          draft_tokens=t([-1]*4,torch.int64),
                          force=t(False,torch.bool),enabled=t([True],torch.bool),active_m=None)
        state=dict(seed=t([[0,1]]*4,torch.int64),
                   seed_lower=t([[2,2],[1,1],[2,1],[2,2]],torch.float32),
                   seed_upper=t([[2,2],[3,2],[2,1],[2,2]],torch.float32),
                   terminal_ids=t([[2,0,0,0]]*4,torch.int32),
                   terminal=t([1]*4,torch.int32),counts=t([3]*4,torch.int32),
                   lower=t([[0,0,1,0],[0,0,1,0],[0,0,2,0],[0,0,1,0]],torch.float32),
                   upper=t([[0,0,1,0],[0,0,2,0],[0,0,2,0],[0,0,1,0]],torch.float32),
                   mask=t([[True,True,True,False]]*4,torch.bool),bad=t([0,0,0,1],torch.int32))
        done=t([False]*4,torch.bool)
        certify_draft_intervals(p,state,done)
        self.assertEqual(done.tolist(),[True,False,True,False])
        self.assertEqual(p.draft_tokens.tolist(),[5,-1,9,-1])
        p.force.fill_(True);done.zero_()
        certify_draft_intervals(p,state,done)
        self.assertEqual(done.tolist(),[False]*4)


if __name__=='__main__':
    unittest.main()
