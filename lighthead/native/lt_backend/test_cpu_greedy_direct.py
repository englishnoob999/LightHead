"""CPU reference checks of the direct greedy certification contract."""
import itertools
import unittest
from .greedy_direct_policy import certified_winner

class TestGreedyDirect(unittest.TestCase):
    def test_unique_gap(self):
        self.assertEqual(certified_winner([9,8,7],[4,1,0],[4.5,2,3]),9)
    def test_touching_intervals_use_target_id_tie(self):
        self.assertEqual(certified_winner([9,3],[1,2],[2,3]),3)
        self.assertIsNone(certified_winner([3,9],[1,2],[2,3]))
    def test_unambiguous_equal_logits(self):
        self.assertEqual(certified_winner([100,2,17],[1,1,1],[1,1,1]),2)
    def test_overlapping(self):
        self.assertIsNone(certified_winner([0,1],[1,2],[3,4]))
    def test_invalid(self):
        for ids,l,u in [
            ([],[],[]),([1,1],[1,1],[2,2]),([-1],[1],[1]),
            ([2147483647],[1],[1]),([1],[float('nan')],[2]),
            ([1],[2],[1]),([1],[1],[float('inf')]),
        ]:
            with self.subTest(ids=ids,l=l,u=u):
                self.assertIsNone(certified_winner(ids,l,u))
        self.assertIsNone(certified_winner([1],[1],[1],expected_count=2))
        self.assertIsNone(certified_winner([1,2],[1,0],[1,0],limit=1))
    def test_exhaustive_interval_corner_soundness(self):
        spans=[(l,u) for l in range(-1,3) for u in range(l,3)]
        for intervals in itertools.product(spans,repeat=3):
            lower,upper=zip(*intervals)
            for ids in ((1,5,13),(13,5,1),(5,13,1)):
                winner=certified_winner(ids,lower,upper)
                if winner is not None:
                    for values in itertools.product(*(range(l,u+1) for l,u in intervals)):
                        expected=min(zip(values,ids),key=lambda t:(-t[0],t[1]))[1]
                        self.assertEqual(winner,expected)
if __name__=='__main__':
    unittest.main()
