import unittest
from lighthead.core.metadata.split_variant import variant_name,parse_split_variant,MODES,TILES

class SplitVariantTest(unittest.TestCase):
    def test_roundtrip(self):
        for bits in range(3,8):
            for mode in MODES:
                for tile in TILES:
                    name=variant_name(bits,mode,tile)
                    self.assertEqual(parse_split_variant(name),(bits,mode,32 if mode=='split' else tile))
    def test_direct(self):
        self.assertEqual(variant_name(8),'int8_direct')
        self.assertEqual(parse_split_variant('int8_direct'),(8,'split',32))
        for mode,tile in [('fused',32),('persistent',32),('split',16)]:
            with self.assertRaises(ValueError):variant_name(8,mode,tile)
    def test_existing_and_invalid(self):
        self.assertIsNone(parse_split_variant('progressive_int5'))
        for name in ('split_int8_high8','split_int8_high5_fused7','split_int8_high5_unknown'):
            with self.assertRaises(ValueError):parse_split_variant(name)
        with self.assertRaises(ValueError):variant_name(5,'unknown')

if __name__=='__main__':unittest.main()
