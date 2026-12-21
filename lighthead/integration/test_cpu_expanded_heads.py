import unittest,tempfile,json,os
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from lighthead.integration.shape_policy import shapes,geometry_ok
from lighthead.integration.public_runtime import capacities,options
from lighthead.integration.vllm.contract import tied_storage_ok,preflight
from lighthead.bounds.bf16 import domain_mask,weight_domain_ok,sanitize,residual_envelope
from lighthead.data.checkpoint_tools.capture import digest
from lighthead.native.qualification_tools.dispatch import bits_bad

class Expanded(unittest.TestCase):
    def test_shapes(self):
        self.assertEqual(shapes(64),list(range(1,17))+[32,64]);self.assertEqual(shapes(32,[32,64]),[32]);self.assertEqual(shapes(64,list(range(1,65))),list(range(1,65)))
        for m in (32,64):
            self.assertTrue(geometry_ok(m,32));self.assertFalse(geometry_ok(m,256))
        self.assertRaises(ValueError,shapes,64,[0]);self.assertRaises(ValueError,shapes,65)
    def test_capacity(self):
        self.assertEqual(capacities(32,32,20,1),([1024,2048],2048));self.assertEqual(capacities(64,32,20,1),([2048,4096],4096));self.assertEqual(capacities(64,32,20,2),([2048],2048))
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'LIGHTHEAD_CACHE_DIR':d,'LIGHTHEAD_MAX_M':'64','LIGHTHEAD_BATCH_SIZES':'1,8,32,64'},clear=True):
            self.assertEqual(options(1)['batch_sizes'],[1,8,32,64]);self.assertEqual(options(1,32)['batch_sizes'],[1,8,32])
    def test_tied_alias(self):
        w=torch.zeros(4096,256,dtype=torch.bfloat16);hf=NS(to_dict=lambda:dict(tie_word_embeddings=True));model=NS(model=NS(embed_tokens=NS(weight=w)))
        self.assertTrue(tied_storage_ok(model,hf,NS(weight=w.view_as(w))));self.assertFalse(tied_storage_ok(model,hf,NS(weight=w.clone())));self.assertFalse(tied_storage_ok(model,hf,NS(weight=w.T)))
    def test_tied_checkpoint(self):
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);cfg=dict(model_type='qwen3',vocab_size=4096,hidden_size=256,tie_word_embeddings=True);(p/'config.json').write_text(json.dumps(cfg))
            save_file({'model.embed_tokens.weight':torch.zeros(4096,256,dtype=torch.bfloat16),'model.norm.weight':torch.ones(256,dtype=torch.bfloat16)},str(p/'model.safetensors'))
            self.assertTrue(preflight(p)['tie_word_embeddings'])
    def test_domain(self):
        x=torch.tensor([0.,-0.,2.**-45,-256.,2.**-46,512.,float('nan'),float('inf'),2.**-133],dtype=torch.bfloat16)
        self.assertEqual(domain_mask(x).tolist(),[True]*4+[False]*5);self.assertTrue(weight_domain_ok(x[:4].reshape(1,-1)));self.assertFalse(weight_domain_ok(x.reshape(1,-1)))
        v,b=sanitize(x);self.assertTrue(bool(b));self.assertTrue(bool((v==0).all()));v,b=sanitize(x[:4]);self.assertFalse(bool(b));self.assertTrue(torch.equal(v,x[:4]))
    def test_bits_and_envelope(self):
        x=torch.tensor([[2.**-40,1.,-1.]],dtype=torch.bfloat16);y=x.clone();y[0,0]=0
        self.assertNotEqual(digest(x),digest(y));self.assertEqual(bits_bad(x,x),0);self.assertEqual(bits_bad(x,y),1)
        v=torch.tensor([0.,2.**-45,1.,4096.],dtype=torch.float64)
        self.assertTrue(bool((residual_envelope(v,4)>v+4*2.**-39).all()))
if __name__=='__main__':unittest.main(verbosity=2)
