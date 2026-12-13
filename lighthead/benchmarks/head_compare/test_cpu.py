import unittest
import torch
from .metrics import candidate_metrics
from .run import select_train,parser

class Test(unittest.TestCase):
    def test_ties(self):
        ref=torch.tensor([[5,4,4,2]],dtype=torch.float16);ids=torch.tensor([[0,1,4]]);vals=torch.tensor([[5,4,-torch.inf]],dtype=torch.float16)
        z=candidate_metrics(ref,ids,vals,2)
        self.assertEqual(z['cert_missing'],1);self.assertEqual(z['head_bit_bad'],0)
    def test_bits(self):
        ref=torch.tensor([[1,2,3,4]],dtype=torch.float16);z=candidate_metrics(ref,torch.tensor([[3,2]]),torch.tensor([[4,2.99]],dtype=torch.float16),2)
        self.assertEqual(z['cert_missing'],0);self.assertEqual(z['head_bit_bad'],1)
    def test_duplicates(self):
        ref=torch.tensor([[1,2,3]],dtype=torch.float16);z=candidate_metrics(ref,torch.tensor([[2,2]]),torch.tensor([[3,3]],dtype=torch.float16),1)
        self.assertEqual(z['duplicate_candidates'],1)
    def test_greedy_recall_different_k(self):
        ref=torch.tensor([[1,2,3]],dtype=torch.float16);z=candidate_metrics(ref,torch.tensor([[2,1]]),torch.tensor([[3,2]],dtype=torch.float16),2,recall_k=1)
        self.assertEqual(z['cert_missing'],0);self.assertEqual(z['topk_recalled'],1)
    def test_train_select(self):
        rows=[dict(family='a',label='slow',status='ok',eligible=True,mean_us=3),dict(family='a',label='fast',status='ok',eligible=True,mean_us=2),dict(family='a',label='invalid',status='invalid_certificate',eligible=False,mean_us=1),dict(family='b',label='other',status='ok',eligible=True,mean_us=4)]
        self.assertEqual({r['label'] for r in select_train(rows)},{'fast','other'})
    def test_batch_defaults(self):
        args=[]
        for key in ('model','asset','capture','tuning-plan','dispatch-plan','out'):args+=['--'+key,'test']
        self.assertEqual(parser().parse_args(args).batch_sizes,[1,2,4,8,16])
    def test_padding(self):
        r=torch.tensor([[1,2,3],[2,3,1]],dtype=torch.float16);ids=torch.tensor([1,2,3]);v=torch.tensor([[2,3,-torch.inf],[3,1,-torch.inf]],dtype=torch.float16);z=candidate_metrics(r,ids,v,1);self.assertEqual(z['head_values'],4);self.assertEqual(z['cert_missing'],0)
if __name__=='__main__':unittest.main()
