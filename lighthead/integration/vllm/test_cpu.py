import json,sys,tempfile,unittest,types
from pathlib import Path
from unittest.mock import patch
from .contract import validate_config,preflight
from .shard import padded_rows,build_shard_head
from .workload import CAPTURE_PROMPTS,LIVE_PROMPTS,tokenize,bank_tokens

def config(model='llama',n=4096,d=256):
    from .contract import CLASSES
    return dict(model_type=model,vocab_size=n,hidden_size=d,tie_word_embeddings=False,architectures=[CLASSES[model][1]])

class CPU(unittest.TestCase):
    def test_geometry(self):
        for model,n,d in [('llama',128256,4096),('qwen3_moe',151936,2048),('qwen3',151936,4096)]:
            self.assertEqual(validate_config(config(model,n,d)),(n,d))
    def test_invalid(self):
        for kwargs in (dict(vocab_size=4097),dict(model_type='other'),dict(architectures=['Other'])):
            with self.assertRaises(ValueError):validate_config(dict(config(),**kwargs))
    def test_preflight(self):
        import torch
        try:from safetensors.torch import save_file
        except ImportError:self.skipTest('safetensors missing')
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'config.json').write_text(json.dumps(config()));w=torch.zeros(4096,256,dtype=torch.float16)
            save_file({'lm_head.weight':w,'model.norm.weight':torch.ones(256,dtype=torch.float16)},str(p/'model.safetensors'))
            self.assertEqual(preflight(p)['model_type'],'llama')
            save_file({'lm_head.weight':w.to(torch.int8),'model.norm.weight':torch.ones(256,dtype=torch.float16)},str(p/'model.safetensors'))
            with self.assertRaises(ValueError):preflight(p)
    def test_workload(self):
        self.assertFalse(set(CAPTURE_PROMPTS)&set(LIVE_PROMPTS))
        a=types.SimpleNamespace(random_input=True,seed=12,input_len=32)
        self.assertEqual(bank_tokens(a,config(),3),bank_tokens(a,config(),3))
        t=types.SimpleNamespace(chat_template='template',apply_chat_template=lambda *a,**kw:[1,2,3]);self.assertEqual(tokenize(t,'hello'),[1,2,3])
    def test_pad(self):
        self.assertEqual(padded_rows(75968),76032);self.assertEqual(padded_rows(128),128)
    def test_shard(self):
        import torch
        w=torch.randn(65,16).half()
        class FakeHead:
            def __init__(self,w,*a,**kw):
                self.approx=w;self.w=w;self.n=len(w);z=torch.ones(len(w),2);self.wn=z;self.qns=[z,z];self.r0=z;self.planes=[(z,z,z,z,2,3)];self.ids=torch.arange(len(w))
        with patch.dict(sys.modules,{'lighthead.native.lt_backend.head':types.SimpleNamespace(NativeRescoreHead=FakeHead)}):h,p=build_shard_head(w,{},'x')
        self.assertEqual(p,128);self.assertEqual(h.n,65);self.assertTrue(torch.equal(w,h.w));self.assertTrue(torch.equal(h.approx[-1],w[-1]));self.assertEqual(h.planes[0][0].shape[0],65)
    def test_local_topk_union(self):
        import torch
        z=torch.randint(-4,5,(8,100));k=9;keep=torch.cat([x>=x.topk(k).values[:,-1:] for x in z.chunk(2,dim=1)],dim=1);global_keep=z>=z.topk(k).values[:,-1:];self.assertFalse(bool((global_keep&~keep).any()))
if __name__=='__main__':unittest.main(verbosity=2)
