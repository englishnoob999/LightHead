import unittest
from .seed_policy import directed_seed_tile

class TestTile(unittest.TestCase):
    def test_default_off(self):
        self.assertEqual(directed_seed_tile(64,4096,fp16=True,env={}),1)
    def test_auto(self):
        env={'LIGHTHEAD_DIRECTED_SEED_TILE':'auto'}
        self.assertEqual(directed_seed_tile(64,4096,fp16=True,env=env),4)
        self.assertEqual(directed_seed_tile(64,8192,fp16=True,env=env),2)
        self.assertEqual(directed_seed_tile(64,8193,fp16=True,env=env),1)
        self.assertEqual(directed_seed_tile(8,4096,fp16=True,env=env),1)
        self.assertEqual(directed_seed_tile(64,4096,fp16=False,env=env),1)
    def test_explicit(self):
        self.assertEqual(directed_seed_tile(32,4096,fp16=True,env={'LIGHTHEAD_DIRECTED_SEED_TILE':'2'}),2)
        self.assertEqual(directed_seed_tile(32,8192,fp16=True,env={'LIGHTHEAD_DIRECTED_SEED_TILE':'4'}),2)
        with self.assertRaises(ValueError):directed_seed_tile(32,4096,fp16=True,env={'LIGHTHEAD_DIRECTED_SEED_TILE':'3'})
if __name__=='__main__':unittest.main()
