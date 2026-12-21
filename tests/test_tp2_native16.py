"""Native-16-bit wire and Gemma softcap regression tests (GPU cases optional)."""
import ast
from pathlib import Path
import unittest

try:
    import torch
except ImportError:
    torch=None


class KernelSignatureContract(unittest.TestCase):
    """Check dtype plumbing even in CPU-only CI without importing Triton."""
    def test_native16_dtype_arguments(self):
        root=Path(__file__).resolve().parents[1]/'lighthead/integration/tensor_parallel'
        files=('wire.py','sync_kernels.py','query_fallback.py','query_optimized.py')
        modules={name:ast.parse((root/name).read_text(encoding='utf-8')) for name in files}
        kernels={d.name:(name,d) for name,tree in modules.items() for d in tree.body
                 if isinstance(d,ast.FunctionDef) and any(isinstance(dec,ast.Attribute) and dec.attr=='jit'
                                                        for dec in d.decorator_list)}
        launches=set()
        for name,tree in modules.items():
            for node in ast.walk(tree):
                if not isinstance(node,ast.Call):continue
                callee=node.func.value if isinstance(node.func,ast.Subscript) else node.func
                if not isinstance(callee,ast.Name) or callee.id not in kernels:continue
                _,target=kernels[callee.id]
                args=[a.arg for a in target.args.args]
                keywords={k.arg for k in node.keywords}
                with self.subTest(file=name,line=node.lineno,kernel=callee.id):
                    if 'DT' in keywords:
                        launches.add(callee.id)
                        self.assertIn('DT',args)
                    if not any(isinstance(a,ast.Starred) for a in node.args):
                        self.assertLessEqual(len(node.args),len(args))
                    if 'DT' in args:
                        self.assertTrue('DT' in keywords or len(node.args)>args.index('DT'),
                                        'native dtype missing at kernel call')
        self.assertTrue({'_fused_short','_tiled_packet','_dense_packet'} <= launches)
        for name,d in kernels.values():
            with self.subTest(file=name,kernel=d.name):
                if any(isinstance(n,ast.Name) and n.id=='DT' and isinstance(n.ctx,ast.Load)
                       for n in ast.walk(d)):
                    self.assertIn('DT',[a.arg for a in d.args.args])


@unittest.skipIf(torch is None,'PyTorch required')
class Native16Wire(unittest.TestCase):
    def test_reference_packet_roundtrip(self):
        from lighthead.integration.tensor_parallel.packet import encode,decode
        for dtype in (torch.float16,torch.bfloat16):
            with self.subTest(dtype=dtype):
                n=16;c=4
                # BF16 exponent-range test: converting this score through FP16
                # would overflow. Both negative zero and sentinel bits survive.
                a=torch.tensor([[1.,-0.,-5.,0.]],dtype=dtype)
                b=torch.tensor([[2.**20 if dtype==torch.bfloat16 else 64.,3.,-2.,0.]],dtype=dtype)
                ids0=torch.tensor([[0,1,2,n]],dtype=torch.int32)
                ids1=torch.tensor([[8,9,10,n]],dtype=torch.int32)
                good=torch.tensor(True)
                p=torch.cat((encode(ids0,a,good,n),encode(ids1,b,good,n)),1)
                ids,z,ok=decode(p,n,c,dtype=dtype)
                self.assertTrue(bool(ok))
                expected=torch.cat((a,b),1);expected[:,[3,7]]=-torch.inf
                self.assertTrue(torch.equal(z.view(torch.int16),expected.view(torch.int16)))
                self.assertTrue(torch.equal(ids,torch.cat((ids0,ids1),1)))

    def test_softcap_threshold_and_sentinel(self):
        from lighthead.integration.vllm.softcap import Softcap16
        for dtype in (torch.float16,torch.bfloat16):
            adapter=Softcap16(30.,'cpu',dtype)
            t=torch.tensor([-10.,0.,5.,20.,100.],dtype=dtype).float()
            self.assertTrue(bool((adapter.widen(t)<=t).all()))
            self.assertTrue(torch.equal(adapter.transform(adapter.widen(t).to(dtype)),adapter.transform(t.to(dtype))))
            keys=torch.tensor([[1,16]])
            z=adapter.compact(torch.tensor([[5.,-torch.inf]],dtype=dtype),keys,16)
            self.assertTrue(bool(torch.isneginf(z[0,1])))

    def test_gpu_query_wire_fused_codec(self):
        if not torch.cuda.is_available():self.skipTest('CUDA required')
        import triton
        from lighthead.integration.tensor_parallel.query_fallback import _dense_packet
        from lighthead.integration.tensor_parallel.wire import wire_dtype
        from lighthead.integration.tensor_parallel.sync_kernels import decode_sync
        from lighthead.integration.tensor_parallel.sync_wire import reference_attach
        dev='cuda';n=16;c=4
        for dtype in (torch.float16,torch.bfloat16):
            idx=torch.tensor([[0,1,2,n//2]],device=dev,dtype=torch.int32)
            vals=torch.tensor([[2.**20 if dtype==torch.bfloat16 else 64.,3.,-2.,-torch.inf]],device=dev,dtype=dtype)
            valid=torch.ones(1,device=dev,dtype=torch.bool)
            rows=torch.zeros(1,device=dev,dtype=torch.int32);count=torch.ones_like(rows);k=count*3
            packets=[]
            # Three valid entries, one sentinel. _emit must encode the
            # dtype-specific negative infinity in a padded slot.
            for rank in (0,1):
                p=torch.zeros((1,c+1),device=dev,dtype=torch.int64)
                _dense_packet[(1,)](idx,vals,valid,rows,count,k,p,n//2,c,rank,c,DT=wire_dtype(dtype),num_warps=4)
                packets.append(p)
            seeds=torch.zeros(1,device=dev,dtype=torch.int64);pos=seeds.clone()
            wire=torch.cat([reference_attach(p,seeds,pos,1) for p in packets],dim=1)
            keys=torch.empty((1,2*c),device=dev,dtype=torch.int32)
            scores=torch.empty_like(keys,dtype=torch.float32);kind=count.clone()
            head_ok,ready=decode_sync(wire,keys,scores,seeds,pos,n,c,topk=3,allow_pad=True,row_kind=kind,dtype=dtype)
            self.assertTrue(bool(head_ok&ready))
            self.assertTrue(torch.equal(scores,vals.float().repeat(1,2)))
            self.assertEqual(int(kind.item()),3)


if __name__=='__main__':unittest.main()
