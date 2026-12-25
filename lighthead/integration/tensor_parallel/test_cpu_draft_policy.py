import itertools
import math
import unittest
from .draft_policy import buckets,merge_winners,certified_winner


class DraftProof(unittest.TestCase):
    def test_exact_winner_with_wide_losers_and_ties(self):
        self.assertEqual(certified_winner([(8,2,2),(3,-2,1),(9,0,2)]),(2,8))
        self.assertIsNone(certified_winner([(8,2,2),(3,0,2)]))
        self.assertIsNone(certified_winner([(8,2,2),(8,2,2)]))
        self.assertEqual(merge_winners([(2,8),(2,3)]),3)
        self.assertEqual(merge_winners([(math.nan,5),(-math.inf,7)]),0)
        self.assertEqual(merge_winners([(math.inf,9),(math.inf,2)]),2)

    def test_exhaustive_global_cutoff_preserves_mapped_winner(self):
        # Deliberately nonmonotone draft-to-target token map. The two
        # shards may discard nonseeds below a shared lower bound, but the
        # true global winner and all its ties must survive.
        ids=(7,1,8,4,0,3)
        for scores in itertools.product(range(-1,2),repeat=6):
            truth=merge_winners(zip(scores,ids))
            for seed0,seed1 in itertools.product(range(3),range(3,6)):
                cutoff=max(scores[seed0],scores[seed1])
                pairs=[]
                for shard,seed in ((range(3),seed0),(range(3,6),seed1)):
                    kept=[i for i in shard if i==seed or scores[i]>=cutoff]
                    exact=certified_winner([(ids[i],scores[i],scores[i]) for i in kept])
                    self.assertIsNotNone(exact)
                    pairs.append(exact)
                self.assertEqual(merge_winners(pairs),truth)
        self.assertEqual(buckets(32),[1,2,4,8,16,32])
        self.assertEqual(buckets(29),[1,2,4,8,16,29])


if __name__=='__main__':unittest.main()
