import random
import unittest


class PrunedUnionProof(unittest.TestCase):
    def test_kth_lower_pruning_never_removes_topk_ties(self):
        rng=random.Random(157)
        for _ in range(256):
            n=128;k=rng.randint(1,32)
            scores=[rng.randint(-20,20) for _ in range(n)]
            lower=[v-rng.randint(0,4) for v in scores]
            upper=[v+rng.randint(0,4) for v in scores]
            lower_kth=sorted(lower,reverse=True)[k-1]
            stock_kth=sorted(scores,reverse=True)[k-1]
            self.assertLessEqual(lower_kth,stock_kth)
            retain={i for i,u in enumerate(upper) if u>=lower_kth}
            exact_support={i for i,v in enumerate(scores) if v>=stock_kth}
            self.assertTrue(exact_support<=retain)
            self.assertGreaterEqual(len(retain),k)
