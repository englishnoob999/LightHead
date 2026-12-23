"""CPU checks for fixed-address arena and public defaults."""
import os,tempfile,threading,unittest
from unittest.mock import patch
import torch
from lighthead.native.lt_backend.workspace import SharedWorkspace
from lighthead.integration.public_runtime import options
from lighthead.research.serving_eval import parser,apply_benchmark_mode

class WorkspaceTests(unittest.TestCase):
    def test_views(self):
        for dtype in (torch.float16,torch.bfloat16):
            a=SharedWorkspace(torch.empty((128,32),dtype=dtype),64,96,4096)
            ptrs=[]
            for name,small,big in zip(a.NAMES,a.candidate_buffers(1,128),a.candidate_buffers(64,128)):
                self.assertEqual(small.data_ptr(),big.data_ptr())
                self.assertEqual(small.shape,(1,128));self.assertEqual(big.shape,(64,128))
                self.assertEqual(small.stride(),(128,1));self.assertTrue(big.is_contiguous())
                self.assertEqual(small.dtype,torch.int32 if name in ('src','dst') else dtype if name in ('lo','hi') else torch.float32)
                ptrs.append(big.data_ptr())
            self.assertEqual(len(set(ptrs)),6)
            self.assertEqual(a.gather(32,32).data_ptr(),a.gather(96,32).data_ptr())
            self.assertTrue(a.gather(32,32).is_contiguous());self.assertEqual(a.gather(32,32).dtype,dtype)
            self.assertEqual(a.bytes,20*64*128+96*32*2+4096)
    def test_endpoint_storage_ablation(self):
        from lighthead.bounds.storage import candidate_buffers
        for dtype in (torch.float16,torch.bfloat16):
            with patch.dict(os.environ,{'LIGHTHEAD_BOUNDS_FP32':'0'}):
                private=candidate_buffers(2,128,'cpu',dtype)
                shared=SharedWorkspace(torch.empty((128,32),dtype=dtype),2,96,4096)
                self.assertEqual([v.dtype for v in private],[torch.float32,torch.float32,dtype,dtype,torch.int32,torch.int32])
                self.assertEqual([v.dtype for v in shared.candidate_buffers(2,128)],[v.dtype for v in private])
            with patch.dict(os.environ,{'LIGHTHEAD_BOUNDS_FP32':'1'}):
                private=candidate_buffers(2,128,'cpu',dtype)
                shared=SharedWorkspace(torch.empty((128,32),dtype=dtype),2,96,4096)
                self.assertEqual([v.dtype for v in private],[torch.float32]*4+[torch.int32]*2)
                self.assertEqual([v.dtype for v in shared.candidate_buffers(2,128)],[v.dtype for v in private])
    def test_shape_switch(self):
        a=SharedWorkspace(torch.empty((128,32),dtype=torch.float16),64,96,4096)
        a.candidate_buffers(64,128)[0].fill_(7);a.candidate_buffers(1,128)[0].fill_(3)
        v=a.candidate_buffers(64,128)[0]
        self.assertTrue(torch.all(v[0]==3));self.assertTrue(torch.all(v[1:]==7))
        a.gather(96,32).fill_(4);a.gather(32,32).fill_(1)
        self.assertTrue(torch.all(a.gather(96,32)[32:]==4))
        for m,n in ((0,128),(65,128),(1,127)):
            with self.assertRaises(ValueError):a.candidate_buffers(m,n)
        for cap,d in ((0,32),(97,32),(32,31)):
            with self.assertRaises(ValueError):a.gather(cap,d)
    def test_stream_guard(self):
        a=SharedWorkspace(torch.empty((128,32),dtype=torch.float16),2,96,4096)
        self.assertTrue(a.admits('stream-a'));self.assertTrue(a.admits('stream-a'))
        self.assertFalse(a.admits('stream-b'))
        result=[];t=threading.Thread(target=lambda:result.append(a.admits('stream-a')));t.start();t.join()
        self.assertEqual(result,[False]);self.assertTrue(a.admits('stream-a'))
    def test_public_defaults(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'LIGHTHEAD_CACHE_DIR':d},clear=True):
            self.assertTrue(options(1)['share_workspace'])
            self.assertFalse(options(2)['share_workspace'])
            os.environ['LIGHTHEAD_SHARE_WORKSPACE']='0'
            self.assertFalse(options(1)['share_workspace'])
            os.environ['LIGHTHEAD_SHARE_WORKSPACE']='1'
            self.assertTrue(options(1)['share_workspace']);self.assertTrue(options(2)['share_workspace'])
            os.environ['LIGHTHEAD_SHARE_WORKSPACE']='bad'
            with self.assertRaisesRegex(ValueError,'LIGHTHEAD_SHARE_WORKSPACE'):options(1)
    def test_cli(self):
        p=parser(False)
        self.assertEqual(apply_benchmark_mode(p.parse_args([])).workspace,'shared')
        self.assertEqual(apply_benchmark_mode(p.parse_args(['--workspace','shared'])).workspace,'shared')
        self.assertEqual(apply_benchmark_mode(p.parse_args(['--workspace','private'])).workspace,'private')
        self.assertEqual(apply_benchmark_mode(p.parse_args(['--tp','2'])).workspace,'private')
        self.assertEqual(apply_benchmark_mode(p.parse_args(['--tp','2','--workspace','shared'])).workspace,'shared')
        for args in (['--mode','match'],['--rescore-backend','torch-native']):
            with self.assertRaises(SystemExit):p.parse_args(args)
        self.assertEqual(parser(False,same_state=True).parse_args(['--workspace','shared']).workspace,'shared')
if __name__=='__main__':unittest.main()
