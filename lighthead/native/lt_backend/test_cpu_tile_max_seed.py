"""The seed subset may be inaccurate while its kth lower bound is safe."""
import random
import unittest


class TileMaxSeedProof(unittest.TestCase):
    def test_distinct_ids_and_certified_subset_cutoff(self):
        rng=random.Random(192)
        for trial in range(100):
            n=1031;b=16;s=32;k=rng.randint(1,s)
            true=[rng.uniform(-100,100) for _ in range(n)]
            approx=[x+rng.uniform(-20,20) for x in true]
            lower=[x-rng.uniform(0,2) for x in true]
            upper=[x+rng.uniform(0,2) for x in true]
            winners=[max(range(start,min(start+b,n)),key=lambda i:(approx[i],-i))
                     for start in range(0,n,b)]
            seed=sorted(winners,key=lambda i:(approx[i],-i),reverse=True)[:s]
            self.assertEqual(len(set(seed)),s)
            cutoff=sorted((lower[i] for i in seed),reverse=True)[k-1]
            self.assertLessEqual(cutoff,sorted(true,reverse=True)[k-1])
            survivors=set(seed)|{i for i in range(n) if upper[i]>=cutoff}
            self.assertTrue(set(sorted(range(n),key=lambda i:true[i],reverse=True)[:k])<=survivors)

    def test_repeated_max_matches_tile_topfew_with_ties_and_tail(self):
        rng=random.Random(128)
        n,b,s=513,128,5
        scores=[rng.randrange(-4,5) for _ in range(n)]
        previous=None
        for r in (1,2,4):
            local=[]
            for start in range(0,n,b):
                keys=[((scores[i]+5)*b+(b-1-i% b),i)
                      for i in range(start,min(start+b,n))]
                expected=sorted(keys,reverse=True)[:r]
                selected=[]
                for _ in range(min(r,len(keys))):
                    winner=max(keys);selected.append(winner);keys.remove(winner)
                self.assertEqual(selected,expected)
                local.extend(i for _,i in selected)
            seed=sorted(local,key=lambda i:(scores[i],-i),reverse=True)[:s]
            self.assertEqual(len(set(seed)),s)
            kth=scores[seed[-1]]
            if previous is not None:self.assertGreaterEqual(kth,previous)
            previous=kth

    def test_bad_hint_can_only_loosen_cutoff(self):
        # All actual best scores in a single tile. The one-max policy
        # deliberately misses the second-best seed, but not the final top-k.
        true=list(range(32,0,-1))+[0]*96
        seed=[0,32,64,96]
        k=4
        cutoff=sorted((true[i] for i in seed),reverse=True)[k-1]
        self.assertEqual(cutoff,0)
        self.assertTrue(all(true[i]>=cutoff for i in range(k)))
