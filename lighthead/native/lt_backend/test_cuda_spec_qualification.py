import unittest
try:
    import torch
    CUDA=torch.cuda.is_available()
except ImportError:
    CUDA=False


@unittest.skipUnless(CUDA,'CUDA required')
class SpecQualificationDiagnosticGPU(unittest.TestCase):
    def test_missing_extra_and_bitwise_difference(self):
        from .spec_qualification import projection_issue
        from types import SimpleNamespace
        stock=torch.tensor([[7.,6.,5.,4.],[7.,6.,5.,4.]],device='cuda',dtype=torch.float16)
        actual=stock.clone()
        actual[0,0]=-torch.inf
        actual[1,1]=5.5
        path=SimpleNamespace(state=dict(seed=torch.tensor([[0],[1]],device='cuda'),
            threshold=torch.tensor([5.,5.],device='cuda'),initial=torch.tensor([5,5],device='cuda'),
            terminal=torch.tensor([3,3],device='cuda')))
        issue=projection_issue(stock,actual,2,path)
        self.assertEqual(issue['missing_ids'],1)
        self.assertEqual(issue['extra_ids'],1)
        self.assertEqual(issue['value_ids'],1)
        self.assertEqual(issue['examples'][0]['is_seed'],[True,False])
        self.assertEqual(issue['examples'][1]['is_seed'],[True])
