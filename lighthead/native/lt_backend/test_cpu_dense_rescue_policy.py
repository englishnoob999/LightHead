import unittest
from .dense_rescue_policy import rescue_buckets,qualification_buckets,selected_bucket,forced_probe_counts


class DenseRescuePolicyTest(unittest.TestCase):
    def test_only_larger_qualified_shapes(self):
        self.assertEqual(qualification_buckets(4,(1,2,4,16,32),128),(4,16,32))
        self.assertEqual(qualification_buckets(4,(4,32),32),(4,))
        self.assertEqual(qualification_buckets(0,(4,8),128),())
        for invalid in ((8,16),(4,4),(4,128),(4,16,8)):
            with self.assertRaises(ValueError):rescue_buckets(4,invalid,128)

    def test_smallest_bucket_and_force(self):
        qs=(4,8,16,32)
        self.assertEqual(forced_probe_counts(qs),(1,5,9,17))
        for count in range(129):
            want=0 if count==0 else next((q for q in qs if q>=count),128)
            self.assertEqual(selected_bucket(count,False,128,qs),want)
            self.assertEqual(selected_bucket(count,True,128,qs),128 if count else 0)
        self.assertEqual(selected_bucket(5,False,128,(4,)),128)
        self.assertEqual(selected_bucket(1,False,128,()),128)
