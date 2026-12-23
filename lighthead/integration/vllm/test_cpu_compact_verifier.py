"""One-hot standard-rejection reference semantics."""
import math
import unittest


def reference(logits,draft,u,noise):
    maximum=max(logits)
    p=math.exp(logits[draft]-maximum)/sum(math.exp(z-maximum) for z in logits) if draft>=0 else 0
    accepted=p>u
    eligible=[i for i,z in enumerate(logits) if z>-math.inf and (draft<0 or i!=draft)]
    token=min(eligible,key=lambda i:(-(logits[i]+noise[i]),i)) if eligible else -1
    return accepted,token


class TestVerifierContract(unittest.TestCase):
    def test_strict_threshold(self):
        self.assertEqual(reference([0.,0.],1,.5,[0.,0.]),(False,0))
    def test_accept(self):
        self.assertEqual(reference([0.,0.],1,.49,[0.,0.]),(True,0))
    def test_masked_draft(self):
        self.assertEqual(reference([0.,-math.inf],1,.01,[0.,0.]),(False,0))
    def test_placeholder_unmodified(self):
        self.assertEqual(reference([0.,1.],-1,.5,[5.,0.]),(False,0))
    def test_residual_excludes_draft(self):
        self.assertEqual(reference([0.,0.],0,.99,[100.,0.]),(False,1))
    def test_original_id_tie(self):
        self.assertEqual(reference([1.,1.,1.],0,.99,[0.,0.,0.]),(False,1))

if __name__=='__main__':
    unittest.main()
